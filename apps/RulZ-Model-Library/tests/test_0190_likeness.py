"""0.19.0 likeness scores: what runs.py keeps of a record, which score batch.likeness_for gives a file, and
Library.runs_view. The record shapes are made by hand after RulZ AI Trainer's history.probe_series (smoothed
[step, value] lists; 'racers' with 'winner' for the probes after a race)."""
import json

import pytest

from rulz_model_library import runs, sources
from rulz_model_library.batch import NOTE_PEOPLE, _likeness_of_files, likeness_for
from rulz_model_library.config import Root, Settings
from rulz_model_library.service import Library
from test_090_runs import wait_until

NAN, INF = float('nan'), float('inf')


@pytest.fixture(autouse=True)
def no_real_detection(monkeypatch):
    monkeypatch.setattr(sources, 'detect_roots', lambda s, wsl=True, cancel=None: [])


def series(rows: dict) -> dict:
    """probe_series' shape from {step: (combined, face, body)}."""
    return {key: [[step, v[i]] for step, v in rows.items() if v[i] is not None]
            for i, key in enumerate(('combined', 'face', 'body'))}


PLAIN = {0: (1.0, 0.5, 2.0), 100: (40.0, 38.0, 45.0), 200: (72.3, 70.1, 76.0), 300: (66.0, 65.0, 68.0)}
RACE_A = {100: (30.0, 31.0, 28.0), 200: (50.0, 52.0, 46.0)}
RACE_AB = {100: (44.0, 45.0, 42.0), 200: (60.0, 61.0, 58.0)}
AFTER = {300: (75.0, 74.0, 77.0)}


def record(probes: dict, config: dict | None = None, names=(), pictures=None) -> dict:
    data = {'id': 'r', 'job': 'job', 'job_dir': '/j', 'probes': probes, 'probe_raw': {'names': list(names)},
            'config_all': config or {}}
    if pictures is not None:
        data['probe_images'] = pictures
    return data


def scores_of(data: dict) -> dict | None:
    return runs._scores(data, data.get('config_all') or {})


def plain_scores(**config):
    return scores_of(record(series(PLAIN), config))


def race_scores(**config):
    probes = {**series({**RACE_A, **AFTER}), 'racers': {'a': series(RACE_A), 'a_b': series(RACE_AB),
                                                        'winner': series(AFTER)}}
    return scores_of(record(probes, {'race': True, **config}, ['a', 'a_b']))


def look(name, meta=None, scores=None, folder='/j', job='job'):
    return likeness_for(name, folder, meta or {}, job, plain_scores() if scores is None else scores)


def combined(name, meta=None, scores=None, **kw):
    score, ranked = look(name, meta, scores, **kw)
    return (score and score['combined']), ranked


# ---------------------------------------------------------------- what is read from a record

def test_the_record_keeps_a_compact_form(tmp_path):
    f = tmp_path / 'r.json'
    f.write_text(json.dumps(record(series(PLAIN))))
    got = runs._read_record(f)['scores']
    assert got['series'][200] == (72.3, 70.1, 76.0) and got['racers'] == {} and got['race'] is False
    assert got['people'] is False and got['relay'] is False and got['lookahead'] is False


def test_a_race_record_keeps_no_mixed_series():
    got = race_scores()
    assert got['series'] == {} and got['names'] == ('a', 'a_b') and got['racers']['winner'] == {300: (75.0, 74.0, 77.0)}


def test_odd_values_count_as_no_score(tmp_path):
    rows = [[1, NAN], [2, INF], [3, -INF], [4, 10 ** 400], [5, '50'], [6, True], [7, None], [8], [9, 1, 2], 'x',
            ['10', 5.0], [True, 5.0], [-1, 5.0], [11.5, 5.0], [12, 33.0], [12, 34.0], [12, NAN]]
    probes = {'combined': rows, 'face': {'12': 1}, 'body': [[12, NAN]]}
    assert scores_of(record(probes))['series'] == {12: (34.0, None, None)}  # the later good entry wins
    f = tmp_path / 'r.json'
    for bad in (None, 5, 'x', [], {}, {'combined': 'x'}, {'racers': [1]}, {'racers': {'a': 3}}, {'face': [[1, 2.0]]}):
        data = record(bad)
        data['probe_images'] = 'x'
        data['probe_raw'] = {'names': 'abc'}
        f.write_text(json.dumps(data))
        assert runs._read_record(f)['scores'] is None
    f.write_text('[' * 100_000)
    assert runs._read_record(f) is None


def test_a_record_with_several_people_is_marked():
    assert scores_of(record(series(PLAIN), pictures=[{'step': 1}, {'person': 'alice'}]))['people'] is True
    assert scores_of(record(series(PLAIN), pictures=[{'step': 1, 'person': ''}]))['people'] is False


# ---------------------------------------------------------------- which score a file has

@pytest.mark.parametrize('name,meta,want', [
    ('job_000200.safetensors', {}, (72.3, True)),
    ('job_000200_high_noise.safetensors', {}, (72.3, True)),
    ('job_000200_low_noise.safetensors', {}, (72.3, True)),
    ('job_000200_r64.safetensors', {}, (72.3, True)),
    ('job_000999.safetensors', {'ss_steps': '100'}, (40.0, True)),  # the header's step comes first
    ('job_000200.safetensors', {'ss_steps': 'x'}, (72.3, True)),
    ('job_000200.safetensors', {'ss_steps': '1' * 50}, (72.3, True)),
    ('job.safetensors', {'ss_steps': '300'}, (66.0, True)),
    ('job_reward_000300.safetensors', {}, (66.0, True)),
    ('job_reward.safetensors', {'ss_steps': '300'}, (66.0, True)),
    ('job.safetensors', {}, (None, False)),  # no step
    ('job_000150.safetensors', {}, (None, False)),  # no probe at that step, and no nearest one
    ('job2_000200.safetensors', {}, (None, False)),  # another job
    ('other.safetensors', {'ss_steps': '200'}, (None, False)),
    ('job_resized.safetensors', {'ss_steps': '200'}, (None, False)),
    ('job_000200_resized.safetensors', {'ss_steps': '200'}, (None, False)),
    ('job_final.safetensors', {'ss_steps': '200'}, (None, False)),
    ('job_switch1_uniform_000200.safetensors', {'ss_steps': '200'}, (None, False)),
])
def test_step_files(name, meta, want):
    assert combined(name, meta) == want


def test_a_state_folder_has_no_score():
    assert look('job_000200.safetensors', folder='/j/state_000200') == (None, False)
    assert look('job_000200.safetensors', folder='C:\\j\\state_000200') == (None, False)
    assert look('job_000200.safetensors', job='') == (None, False)


def test_a_best_file_shows_its_own_value():
    score, ranked = look('job_best.safetensors', {'ss_steps': '200', 'likeness_best': '72.34'})
    assert ranked and score == {'combined': 72.3, 'face': 70.1, 'body': 76.0, 'step': 200, 'from': 'file',
                                'person': '', 'note': ''}
    # the record says something else for that step, or has no probe there: the file's own value alone
    for step in ('100', '999'):
        score, ranked = look('job_best.safetensors', {'ss_steps': step, 'likeness_best': '72.34'})
        assert (score['combined'], score['face'], score['body'], ranked) == (72.3, None, None, step == '999')
    # 72.25 in the header is the record's 72.3: the same number, so the best file and its step file tie
    assert combined('job_best.safetensors', {'ss_steps': '200', 'likeness_best': '72.25'})[0] == 72.3


@pytest.mark.parametrize('value', ['nan', 'inf', '-inf', '1e999', 'abc', '', None, True, '9' * 400, 10 ** 400])
def test_a_damaged_best_value_is_no_score(value):
    assert look('job_best.safetensors', {'ss_steps': '200', 'likeness_best': value}) == (None, False)


def test_a_best_file_in_a_run_without_scores_is_not_ranked():
    score, ranked = likeness_for('job_best.safetensors', '/j', {'ss_steps': '200', 'likeness_best': '50'}, 'job', None)
    assert score['combined'] == 50.0 and ranked is False
    assert likeness_for('job_000200.safetensors', '/j', {}, 'job', None) == (None, False)


def test_face_only_and_body_only_are_never_the_highest():
    for kind, other in (('face', 'body'), ('body', 'face')):
        score, ranked = look(f'job_best_{kind}.safetensors', {'ss_steps': '200', f'likeness_best_{kind}': '99.00'})
        assert not ranked and score['combined'] is None and score[kind] == 99.0 and score[other] is None
        score, ranked = look(f'job_best_{kind}.safetensors', {'ss_steps': '200'})  # a fine-tune's carries none
        assert not ranked and score['from'] == 'run' and score['combined'] == 72.3 and kind in score['note']


def test_held_out_and_fine_tune_best():
    score, ranked = look('job_holdout_best.safetensors', {'ss_steps': '200', 'holdout_best': '0.9100'})
    assert not ranked and score['combined'] == 72.3 and 'held-out' in score['note']
    assert combined('job_best.safetensors', {'ss_steps': '200'}) == (72.3, True)  # a fine-tune's best
    assert combined('job_best.safetensors', {}) == (None, False)


def test_a_persons_own_best():
    score, ranked = look('job_best_alice.safetensors', {'ss_steps': '200', 'likeness_best': '88.00',
                                                        'likeness_person': 'alice'})
    assert not ranked and score['person'] == 'alice' and score['combined'] == 88.0 and score['face'] is None
    score, ranked = look('job_best_face_alice.safetensors', {'likeness_best_face': '81', 'likeness_person': 'alice'})
    assert not ranked and score['combined'] is None and score['face'] == 81.0 and score['person'] == 'alice'
    assert look('job_best_alice.safetensors', {'ss_steps': '200', 'likeness_best': '88'}) == (None, False)
    assert look('job_best.safetensors', {'ss_steps': '200', 'likeness_person': 'alice'}) == (None, False)
    odd = 'a\n\x00<b>' + 'x' * 99
    score, _ = look('job_best_alice.safetensors', {'likeness_best': '8', 'likeness_person': odd})
    assert score['person'] == ('a<b>' + 'x' * 99)[:40]


def test_several_people_the_series_is_the_weakest_ones():
    people = scores_of(record(series(PLAIN), pictures=[{'person': 'alice'}]))
    for name, meta in (('job_000200.safetensors', {}),
                       ('job_best.safetensors', {'ss_steps': '200', 'likeness_best': '72.30'})):
        score, ranked = look(name, meta, people)
        assert ranked and "Weakest person's" in score['note']
    score, ranked = look('job_holdout_best.safetensors', {'ss_steps': '200'}, people)
    assert not ranked and 'held-out' in score['note'] and "Weakest person's" in score['note']
    score, _ = look('job_best.safetensors', {'likeness_best': '5', 'likeness_weakest': 'bob'})
    assert "Weakest person's" in score['note']


def test_race_files_use_their_own_series():
    s = race_scores()
    raced = {'rulztrainer_race': 'a_b: learning_rate=1e-4'}
    assert combined('job_a_000100.safetensors', raced, s) == (30.0, True)
    assert combined('job_a_b_000100.safetensors', raced, s) == (44.0, True)  # the longest name first
    assert combined('job_a_b_dropped.safetensors', {'ss_steps': '200'}, s) == (60.0, True)
    assert combined('job_a_final.safetensors', {'ss_steps': '200'}, s) == (50.0, True)
    assert combined('job_a.safetensors', {'ss_steps': '200'}, s) == (50.0, True)  # stopped before decided
    assert combined('job_000300.safetensors', raced, s) == (75.0, True)  # after the race
    assert combined('job.safetensors', {'ss_steps': '200', **raced}, s) == (60.0, True)  # the last one's own
    assert combined('job_000200.safetensors', {}, s) == (None, False)  # whose step 200 is not said
    assert combined('job_000200.safetensors', {'rulztrainer_race': 'nobody: x'}, s) == (None, False)
    assert combined('job_c_000100.safetensors', {}, s) == (None, False)
    assert combined('job_a_000300.safetensors', raced, s) == (None, False)  # its own series has no probe there


def test_a_race_best_file():
    s = race_scores()
    score, ranked = look('job_best.safetensors', {'ss_steps': '200', 'likeness_best': '60.00'}, s)
    assert ranked and (score['combined'], score['face']) == (60.0, 61.0)  # one racer matches
    score, ranked = look('job_best.safetensors', {'ss_steps': '200', 'likeness_best': '55.00'}, s)
    assert not ranked and (score['combined'], score['face']) == (55.0, None)  # none does
    score, ranked = look('job_a_best.safetensors', {'ss_steps': '999', 'likeness_best': '55.00'}, s)
    assert ranked and score['combined'] == 55.0  # its racer is known by the name
    twins = scores_of(record({'racers': {'a': series(RACE_A), 'b': series(RACE_A)}}, {'race': True}, ['a', 'b']))
    score, ranked = look('job_best.safetensors', {'ss_steps': '200', 'likeness_best': '50.00'}, twins)
    assert not ranked and score['face'] is None


def test_a_race_without_its_own_series_shows_none():
    mixed = scores_of(record(series(PLAIN), {'race': True}))
    assert mixed is None
    assert likeness_for('job_000200.safetensors', '/j', {}, 'job', mixed) == (None, False)
    assert combined('job_000200.safetensors', {'rulztrainer_race': 'a: x'}) == (None, False)


def test_weights_that_may_differ_from_the_probed_ones():
    step = {'ss_steps': '300'}
    lookahead = plain_scores(keel_lookahead=True)
    assert combined('job.safetensors', step, lookahead) == (None, False)  # a pull after the last probe
    assert combined('job_000300.safetensors', step, lookahead) == (66.0, True)  # saved before its probe
    assert combined('job_reward.safetensors', step, lookahead) == (66.0, True)
    for key in ('keel_lookahead_holdout', 'probe_async'):  # a pull between the save and the probe of a step
        early = plain_scores(keel_lookahead=True, **{key: True})
        assert combined('job_000300.safetensors', step, early) == (None, False)
        assert combined('job_holdout_best.safetensors', step, early) == (None, False)
        assert combined('job_best.safetensors', {'ss_steps': '200', 'likeness_best': '72.31'}, early) == (72.3, True)
        assert combined('job_000300.safetensors', step, plain_scores(**{key: True})) == (66.0, True)
    relay = race_scores(race_follow=True)
    assert combined('job_a_dropped.safetensors', {'ss_steps': '200'}, relay) == (None, False)
    assert combined('job_a_final.safetensors', {'ss_steps': '200'}, relay) == (50.0, True)


def test_a_best_file_the_record_contradicts_is_not_ranked():
    assert combined('job_best.safetensors', {'ss_steps': '200', 'likeness_best': '99.0'}) == (99.0, False)
    assert combined('job_best.safetensors', {'ss_steps': '250', 'likeness_best': '99.0'}) == (99.0, True)


def test_the_last_racers_best_after_the_race_has_its_face_and_body():
    score, ranked = look('job_a_best.safetensors', {'ss_steps': '300', 'likeness_best': '75.02'}, race_scores())
    assert (score['combined'], score['face'], score['body'], ranked) == (75.0, 74.0, 77.0, True)


def test_an_older_record_with_config_only(tmp_path):
    data = record(series(PLAIN))
    del data['config_all'], data['probe_raw']
    data['config'] = {'race': True}
    f = tmp_path / 'r.json'
    f.write_text(json.dumps(data))
    assert runs._read_record(f)['scores'] is None  # a race without its split: the mixed series is nobody's
    data['config'] = 'odd'
    f.write_text(json.dumps(data) + ' ')
    assert runs._read_record(f)['scores']['race'] is False


def test_one_file_that_names_a_person_marks_the_run():
    def rec(name, meta):
        return {'name': name, 'folder': '/j', 'meta': meta, 'run': {'how': 'folder'}}

    files = [rec('job_000200.safetensors', {}), rec('job_best_alice.safetensors', {'likeness_person': 'alice',
                                                                                 'likeness_best': '80'})]
    scores = plain_scores()
    assert _likeness_of_files(files, 'job', scores)[0][0]['note'] == NOTE_PEOPLE
    assert _likeness_of_files(files[:1], 'job', scores)[0][0]['note'] == '' and scores['people'] is False


def test_odd_input_never_raises():
    for meta in (None, [], {'ss_steps': [], 'likeness_best': {}}, {'rulztrainer_race': 7, 'ss_steps': '\u00b2'}):
        for name in ('', 'job', 'job_best.safetensors', 'job_000200.safetensors'):
            likeness_for(name, '', meta, 'job', race_scores())


# ---------------------------------------------------------------- the view

def make_run(tmp_path, make_st, probes, files: dict, config=None):
    out = tmp_path / 'out'
    job = out / 'job'
    for i, (name, meta) in enumerate(files.items()):
        make_st(job / name, {'w': ('F32', [4 + i])}, meta)
    hist = out / '_history'
    hist.mkdir(parents=True)
    data = record(probes, config)
    data.update(id='run-1', job_dir=str(job), started=1000.0)
    (hist / 'run-1.json').write_text(json.dumps(data))
    return out


def open_library(tmp_path, out):
    lib = Library(Settings(roots=[Root('t', 'Trainer', 'win', str(out), 'trainer')], hash_auto=False),
                  data_dir=tmp_path / 'data')
    lib.rescan()
    wait_until(lambda: not lib.scan_status()['running'])
    return lib


def test_runs_view_scores_the_files_and_marks_the_highest(tmp_path, make_st):
    probes = series(PLAIN)
    probes['combined'].append([400, NAN])
    out = make_run(tmp_path, make_st, probes, {
        'job_000100.safetensors': {'ss_steps': '100'},
        'job_000200.safetensors': {'ss_steps': '200'},
        'job_000400.safetensors': {'ss_steps': '400'},
        'job_best.safetensors': {'ss_steps': '200', 'likeness_best': '72.31'},
        'job_best_face.safetensors': {'ss_steps': '200', 'likeness_best_face': '99.00'},
        'state_000200/job_000200.safetensors': {'ss_steps': '200'},
    })
    (out / 'renamed.safetensors').write_bytes((out / 'job' / 'job_000200.safetensors').read_bytes())
    lib = open_library(tmp_path, out)
    try:
        lib.start_hashing()
        wait_until(lambda: not lib.hash_status()['running'])
        wait_until(lambda: (lib.file('win:' + str(out / 'renamed.safetensors')) or {}).get('run') is not None)
        (run,) = lib.runs_view()
        by_path = {f['path'][len(str(out)) + 1:].replace('\\', '/'): f for f in run['files']}
        top = {p for p, f in by_path.items() if f.get('likeness_top')}
        assert top == {'job/job_000200.safetensors', 'job/job_best.safetensors', 'renamed.safetensors'}
        assert by_path['renamed.safetensors']['likeness'] == by_path['job/job_000200.safetensors']['likeness']
        assert by_path['job/job_000100.safetensors']['likeness']['combined'] == 40.0
        assert by_path['job/job_best_face.safetensors']['likeness_top'] is False
        for p in ('job/job_000400.safetensors', 'job/state_000200/job_000200.safetensors'):
            assert 'likeness' not in by_path[p] and 'likeness_top' not in by_path[p]
        json.dumps(run, allow_nan=False)
        assert lib.runs_view() == [run]  # unchanged: the page is not drawn again
        # nothing of the scores goes into the index or the file records
        assert set(lib.file(by_path['job/job_000200.safetensors']['key'])['run']) == {
            'run_id', 'job', 'started', 'trigger_word', 'arch', 'how'}
    finally:
        lib.close()


def test_runs_view_of_a_record_without_scores_is_as_before(tmp_path, make_st):
    out = make_run(tmp_path, make_st, {'face': [], 'body': [], 'combined': []},
                   {'job_000100.safetensors': {'ss_steps': '100'}, 'job_000200.safetensors': {'ss_steps': '200'}})
    lib = open_library(tmp_path, out)
    try:
        wait_until(lambda: lib.runs_view() != [])
        (run,) = lib.runs_view()
        assert len(run['files']) == 2 and not any('likeness' in f or 'likeness_top' in f for f in run['files'])
    finally:
        lib.close()
