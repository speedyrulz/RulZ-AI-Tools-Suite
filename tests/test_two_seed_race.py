"""One answer from a two-seed race: pairing the runs, the joint verdict, races.json, queueing both seeds, and "Use this
side" with its Undo. Made-up runs, no trainer, no GPU."""
import asyncio
import json
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import yaml
from nicegui import ui
from PIL import Image

from rulz_optimizer import advisor, bridge, people, race, races, runs, settings, yourruns
from rulz_optimizer.knowledge import load
from rulz_optimizer.ui import common, recommend_page, runs_page
from test_audit_2026_12_ui import env, find_runs, settle, wait_for, with_trainer  # noqa: F401 (env is a fixture)
from test_wave_c_ui import past, use_recipe, history
from test_wave_d_ui import JOB, dialog_boxes, export_file, open_race, recommend_klein

APP = Path(__file__).resolve().parents[1]
MODEL = 'flux2_klein'
ROWS = [{'name': 'current'}, {'name': 'lr2e-5', 'learning_rate': 2e-5}, {'name': 'lr1e-4', 'learning_rate': 1e-4},
        {'name': 'twin'}]
# per seed: the second-half score of each row
SCORES = {42: {'current': 50, 'lr2e-5': 70, 'lr1e-4': 40, 'twin': 51},
          1234: {'current': 52, 'lr2e-5': 68, 'lr1e-4': 66, 'twin': 52}}


def cfg(seed=42, job='r', folder='/data/elena', trigger='elena', **extra):
    out = {'job_name': job, 'model_arch': MODEL, 'steps': 1000, 'seed': seed, 'race': True, 'race_configs': ROWS,
           'learning_rate': 5e-5, 'network_type': 'lora', 'trigger_word': trigger,
           'datasets': [{'path': folder, 'repeats': 1, 'trigger': trigger}], 'output_dir': '/out'}
    out.update(extra)
    return out


def write_run(base, name, scores, done=True, **kwargs):
    path = base / name
    path.mkdir(parents=True, exist_ok=True)
    config = cfg(job=name, **kwargs)
    (path / 'config.yaml').write_text(yaml.safe_dump(config), encoding='utf-8')
    lines = [json.dumps({'step': step, 'racer': racer, 'combined_norm_ema': value, 'face_norm': value})
             for racer, value in scores.items() for step in (600, 1000)]
    (path / 'likeness.jsonl').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    (path / 'status.json').write_text(json.dumps({'done': done}), encoding='utf-8')
    return path


def two(base, **second):
    a = write_run(base, 'race_a', SCORES[42])
    b = write_run(base, 'race_a_s2', SCORES[1234], seed=1234, **second)
    return runs.load_run(a), runs.load_run(b)


def other(path='x', **kwargs):
    return SimpleNamespace(path=path, config=cfg(**kwargs))


@pytest.fixture
def real():
    return load(APP / 'knowledge')


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv('RULZ_OPT_CONFIG_DIR', str(tmp_path / 'cfg'))
    settings.reset()
    yield tmp_path
    settings.reset()


# ---------------------------------------------------------------------------------------------------------------------
# pairing
# ---------------------------------------------------------------------------------------------------------------------

def test_pair_is_the_same_setup_with_the_other_seed():
    run = other('a', job='r')
    good = other('b', seed=1234, job='r_s2', output_dir='/elsewhere', device='cuda:1')
    assert race.pair_of(run, [run, good]) is good
    # the vast.ai fleet's copy of the folder, with and without its digest: only when races.json links the two
    for folder in ('datasets/elena', 'datasets/elena_1a2b3c4d'):
        vast = other('v', seed=1234, folder=folder)
        assert race.pair_of(run, [vast]) is None and race.pair_of(run, [vast], lambda o: True) is vast
    usual = other('c', seed=7)
    assert race.pair_of(run, [usual, good]) is good, 'the usual second seed first'


@pytest.mark.parametrize('change', [
    {'seed': 42}, {'seed': 1234, 'steps': 2000}, {'seed': 1234, 'trigger': 'maria'},
    {'seed': 1234, 'folder': '/data/maria'}, {'seed': 1234, 'model_arch': 'krea2'},
    {'seed': 1234, 'race_configs': ROWS[:3]}, {'seed': 1234, 'learning_rate': 1e-4},
    {'seed': 1234, 'folder': '/data/elena_20250101'}])
def test_wrong_pairs_are_not_made(change):
    assert race.pair_of(other('a'), [other('b', **change)]) is None


def test_generic_folder_names_need_the_very_same_path():
    run = other('a', folder='/data/elena/images')
    assert race.pair_of(run, [other('b', seed=1234, folder='/data/maria/images')]) is None
    assert race.pair_of(run, [other('b', seed=1234, folder='/data/elena/images')]) is not None


# ---------------------------------------------------------------------------------------------------------------------
# the joint verdict
# ---------------------------------------------------------------------------------------------------------------------

def test_joint_words(tmp_path):
    a, b = two(tmp_path)
    joint = race.joint_verdict(race.race_verdict(a), race.race_verdict(b))
    assert joint.final and joint.reference == 'current'
    words = {r.name: r.word for r in joint.rows}
    assert words == {'lr2e-5': race.AHEAD, 'lr1e-4': race.DISAGREE}
    close = write_run(tmp_path, 'close', {**SCORES[1234], 'lr2e-5': 53, 'lr1e-4': 20}, seed=1234)
    joint = race.joint_verdict(race.race_verdict(a), race.race_verdict(runs.load_run(close)))
    assert {r.name: r.word for r in joint.rows} == {'lr2e-5': race.CLOSE, 'lr1e-4': race.BEHIND}


def test_a_row_that_left_or_has_no_probes_gets_no_verdict(tmp_path):
    a = runs.load_run(write_run(tmp_path, 'a', SCORES[42]))
    scores = {k: v for k, v in SCORES[1234].items() if k != 'lr2e-5'}
    b = runs.load_run(write_run(tmp_path, 'b', scores, seed=1234, done=False))
    joint = race.joint_verdict(race.race_verdict(a), race.race_verdict(b))
    assert not joint.final
    assert {r.name: r.word for r in joint.rows}['lr2e-5'] == race.NO_VERDICT


# ---------------------------------------------------------------------------------------------------------------------
# races.json
# ---------------------------------------------------------------------------------------------------------------------

def entry(**extra):
    out = {'folders': ['/data/elena'], 'model': MODEL, 'subject': 'elena', 'key': 'learning_rate', 'current': 5e-5, 'rows': ROWS,
           'sides': {'lr2e-5': {'learning_rate': 2e-5}, 'lr1e-4': {'learning_rate': 1e-4}}, 'steps': 1000,
           'seeds': {'42': {'job': 'race_a', 'queued': True}, '1234': {'job': 'race_a_s2', 'queued': True}}}
    out.update(extra)
    return out


def test_outcome_is_saved_in_the_matching_entry(home, real):
    wrong_person = races.record(entry(subject='maria'))
    key = races.record(entry())
    a, b = two(home)
    joint = race.joint_verdict(race.race_verdict(a), race.race_verdict(b))
    assert races.save_outcome(real, [a, b], joint)
    data = races.load()
    assert 'outcome' not in data[wrong_person]
    out = data[key]['outcome']
    assert out['ahead'] == ['lr2e-5'] and out['disagree'] == ['lr1e-4'] and out['subject'] == 'elena'
    assert out['gaps']['lr2e-5'] == [20.0, 16.0]
    before = races.races_path().stat().st_mtime_ns
    assert races.save_outcome(real, [a, b], joint) and races.races_path().stat().st_mtime_ns == before
    found, same = races.latest(data, MODEL, 'learning_rate', 'elena', ['/data/elena'])
    assert same and races.line(found, same) == \
        'Your race on this person (2 seeds): lr2e-5 ahead of 5e-05 by 20.0 and 16.0 points; ' \
        'the seeds disagree about lr1e-4.'
    found, same = races.latest(data, MODEL, 'learning_rate', 'maria', ['/data/maria'])
    assert not same and races.line(found, same).startswith('Your race on another person (2 seeds): ')
    assert 'elena' not in races.line(found, same)


def test_without_an_entry_the_setting_is_derived_only_when_clear(home, real):
    a, b = two(home)
    joint = race.joint_verdict(race.race_verdict(a), race.race_verdict(b))
    assert races.save_outcome(real, [a, b], joint)
    (made,) = races.load().values()
    assert made['key'] == 'learning_rate' and made['sides']['lr1e-4'] == {'learning_rate': 1e-4}
    races.races_path().unlink()
    rows = [{'name': 'current'}, {'name': 'mine', 'learning_rate': 1e-5}]
    for run in (a, b):
        run.config['race_configs'] = rows
    assert not races.save_outcome(real, [a, b], joint) and races.load() == {}


def test_damaged_and_odd_races_json(home, real):
    path = races.races_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{not json', encoding='utf-8')
    assert races.load() == {}
    races.record(entry())
    assert len(races.load()) == 1 and list(path.parent.glob('races.unreadable-*.json'))
    good = entry(outcome={'ahead': ['lr2e-5', 'nogaps', 3], 'gaps': {'lr2e-5': [1, 'x'], 'other': None},
                          'subject': 5})
    path.write_text(json.dumps({'a': 1, 'b': {'model': MODEL}, 'c': good, 'd': entry(key='no_such_setting'),
                                'e': entry(rows='x'), 'f': entry(sides={'s': 'x'}, outcome='x')}), encoding='utf-8')
    data = races.load()
    assert sorted(data) == ['c', 'f']
    assert data['c']['outcome']['ahead'] == [] and data['f']['sides'] == {} and 'outcome' not in data['f']


def test_changes_take_only_race_settings_that_differ(real):
    from rulz_optimizer.recommend import Goals, recommend
    rec = recommend(real, MODEL, None, Goals(trigger='elena', vram_gb=24))
    assert races.changes(rec, {'learning_rate': 5e-5}) == {}
    assert races.changes(rec, {'learning_rate': 2e-5, 'model_path': 'x', 'job_name': 'y'}) == {'learning_rate': 2e-5}
    new = races.apply_side(rec, {'learning_rate': 2e-5}, 'learning_rate', 'lr2e-5')
    assert rec.choices['learning_rate'].value == 5e-5 and new.config()['learning_rate'] == 2e-5
    text = advisor.build_context(real, MODEL, rec=new)
    assert 'Chosen by the user.' in text and 'your race' not in text.lower() and 'lr2e-5 was ahead' not in text


# ---------------------------------------------------------------------------------------------------------------------
# queueing both seeds
# ---------------------------------------------------------------------------------------------------------------------

class Queue:
    """bridge.queue_local: answers in turn (the last one stays)."""

    def __init__(self, *answers):
        self.answers, self.calls = list(answers), []
        self.on_call = None

    def __call__(self, inst, path, who):
        self.calls.append(Path(path).stem)
        if self.on_call:
            self.on_call()
        return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]


async def queue_both(h):
    await recommend_klein(h)
    await open_race(h)
    dialog_boxes(h)[recommend_page.RACE_SECOND_LINE].set_value(True)
    h.click(h.dialog_button('Queue locally'))


def text_of(h):
    return ' '.join(h.labels('recommend'))


def pending_buttons(h):
    return h.els(ui.button, lambda e: e.text == recommend_page.QUEUE_SECOND_BUTTON, 'recommend')


def test_the_second_seed_box_doubles_the_steps_shown(env):
    async def scenario(h):
        await recommend_klein(h)
        await open_race(h)
        box = dialog_boxes(h)[recommend_page.RACE_SECOND_LINE]
        box.set_value(True)
        assert '4 rows x 1000 steps x 2 seeds = 8000 training steps.' in h.dialog_labels()
        assert '4 rows x 1000 steps = 4000 training steps.' not in h.dialog_labels()
        box.set_value(False)
        assert '4 rows x 1000 steps = 4000 training steps.' in h.dialog_labels()
    env(scenario)


def test_both_seeds_are_queued_once_and_recorded_with_their_final_names(env):
    with_trainer(env, env.tmp)
    q = Queue(bridge.QueueResult(True, 'Queued.', JOB + '_2'), bridge.QueueResult(True, 'Queued two.', JOB + '_s2_3'))
    env.monkeypatch.setattr(bridge, 'queue_local', q)

    async def scenario(h):
        await queue_both(h)
        await wait_for(lambda: races.load() and 'Seed 1234: ' in text_of(h), what='both queued')
        assert q.calls == [JOB, JOB + '_s2'] and not pending_buttons(h)
        (saved,) = races.load().values()
        assert saved['seeds'] == {'42': {'job': JOB + '_2', 'queued': True},
                                  '1234': {'job': JOB + '_s2_3', 'queued': True}}
        assert saved['key'] == 'learning_rate' and saved['subject'] == 'myphotos' and saved['current'] == 5e-5
        assert saved['sides']['lr2e-5'] == {'learning_rate': 2e-5}
        assert [r['name'] for r in saved['rows']] == ['current', 'lr2e-5', 'lr1e-4', 'twin']
    env(scenario)


def test_a_failed_second_seed_can_be_queued_alone(env):
    with_trainer(env, env.tmp)
    q = Queue((True, 'Queued.'), (False, 'The queue said no.'), (True, 'Queued late.'))
    env.monkeypatch.setattr(bridge, 'queue_local', q)

    async def scenario(h):
        await queue_both(h)
        await wait_for(lambda: pending_buttons(h), what='the button')
        assert 'Seed 42 is queued. Seed 1234 is not queued.' in text_of(h) and 'The queue said no.' in text_of(h)
        (saved,) = races.load().values()
        assert saved['seeds']['1234']['queued'] is False and saved['seeds']['42']['queued'] is True
        (btn,) = pending_buttons(h)
        h.click(btn)
        h.click(btn)  # a second click queues nothing more
        await wait_for(lambda: 'Queued late.' in text_of(h), what='the second seed')
        assert q.calls == [JOB, JOB + '_s2', JOB + '_s2'] and not pending_buttons(h)
        await wait_for(lambda: next(iter(races.load().values()))['seeds']['1234']['queued'], what='the record')
    env(scenario)


def test_a_page_that_changed_between_the_seeds_says_the_first_is_queued(env):
    with_trainer(env, env.tmp)
    q = Queue((True, 'Queued.'))
    env.monkeypatch.setattr(bridge, 'queue_local', q)

    async def scenario(h):
        def change():
            if len(q.calls) == 1:
                h.state.rec = None

        q.on_call = change
        await queue_both(h)
        await wait_for(lambda: pending_buttons(h), what='the button')
        assert q.calls == [JOB]
        assert any(t.startswith(f'Race {JOB}: seed 42 is queued') for t in h.labels('recommend'))
        assert any('Seed 42 is queued. Seed 1234 is not queued.' in n for n in h.notices())
        h.click(pending_buttons(h)[0])
        await wait_for(lambda: len(q.calls) == 2, what='only the second')
        assert q.calls == [JOB, JOB + '_s2']
    env(scenario)


def test_vast_asks_about_the_files_once_for_both_seeds(env):
    with_trainer(env, env.tmp)
    calls = []

    def queue(inst, path, job, folders, upload=False):
        calls.append((job, upload))
        if not upload:
            return bridge.QueueResult(False, 'rulz: would upload these from this computer:\n  /x/ref.png\n'
                                             'Run again with --upload-local-files.')
        return bridge.QueueResult(True, 'Queued.', job)

    env.monkeypatch.setattr(bridge, 'validate', lambda inst, path: (True, 'Valid.'))
    env.monkeypatch.setattr(bridge, 'queue_vast', queue)

    async def scenario(h):
        await recommend_klein(h)
        await open_race(h)
        dialog_boxes(h)[recommend_page.RACE_SECOND_LINE].set_value(True)
        h.click(h.dialog_button('Queue on vast.ai'))
        await wait_for(lambda: h.open_dialogs() and 'Send these files to vast.ai too?' in h.dialog_labels(),
                       what='the question')
        h.click(h.dialog_button('Send and queue'))
        await wait_for(lambda: len(calls) == 4, what='both queued')
        await settle(0.2)
        assert not h.open_dialogs()
        assert calls == [(JOB, False), (JOB, True), (JOB + '_s2', False), (JOB + '_s2', True)]
    env(scenario)


# ---------------------------------------------------------------------------------------------------------------------
# the Recommend row, Use this side and Undo
# ---------------------------------------------------------------------------------------------------------------------

def outcome(subject):
    return {'ahead': ['lr2e-5'], 'behind': [], 'close': [], 'disagree': [], 'gaps': {'lr2e-5': [5.1, 6.0]},
            'subject': subject, 'time': 1.0}


def mine(h, **extra):
    """An entry of this person: the folder recommend_klein scans."""
    return entry(**{'outcome': outcome('myphotos'), 'subject': 'myphotos', 'folders': [str(h.tmp / 'myphotos')],
                    **extra})


def side_buttons(h):
    return h.els(ui.button, lambda e: e.text == 'Use this side', 'recommend')


def test_another_persons_result_is_shown_without_a_button(env):
    async def scenario(h):
        races.record(entry(outcome=outcome('maria')))
        await recommend_klein(h)
        await wait_for(lambda: 'Your race on another person (2 seeds): lr2e-5 ahead of 5e-05 by 5.1 and 6.0 points.'
                       in h.labels('recommend'), what='the line')
        assert not side_buttons(h) and 'maria' not in text_of(h)
    env(scenario)


def test_use_this_side_then_recipe_then_undo(env):
    with_trainer(env, env.tmp)
    env.monkeypatch.setattr(bridge, 'validate', lambda inst, path: (True, 'Valid.'))

    async def scenario(h):
        env.monkeypatch.setattr(bridge, 'history_runs',
                                lambda inst: history(h, past('a', 78, job='elena_v3'), past('b', 60, job='elena_v2')))
        races.record(mine(h))
        await recommend_klein(h)
        before = h.state.rec
        await wait_for(lambda: side_buttons(h), what='the button')
        h.click(side_buttons(h)[0])
        await wait_for(lambda: h.open_dialogs(), what='the confirm')
        assert 'learning_rate: 5e-05 -> 2e-05' in h.dialog_labels()
        h.click(h.dialog_button('Use this side'))
        await wait_for(lambda: h.state.rec is not before, what='the side')
        sided = h.state.rec
        assert sided.choices['learning_rate'].value == 2e-5 and sided.choices['learning_rate'].origin == 'race_side'
        assert 'Using the lr2e-5 side of your race of learning_rate.' in h.labels('recommend')
        assert 'Your race' in h.labels('recommend') and not side_buttons(h), 'the value is that side already'
        h.field('Job name', ui.input, 'recommend').set_value('sided')
        h.click(h.button('Save YAML', 'recommend'))
        await wait_for(export_file(h, 'sided').exists, what='the file')
        assert '# Values from your race: learning_rate' in export_file(h, 'sided').read_text(encoding='utf-8')
        # a recipe on top: Undo goes back to the side, not further
        await use_recipe(h)
        h.click(h.dialog_button('Use recipe'))
        await wait_for(lambda: h.state.rec is not sided, what='the recipe')
        h.click(h.button('Undo', 'recommend'))
        await wait_for(lambda: h.state.rec is sided, what='back to the side')
        # the earlier change is back with its line and its Undo
        assert 'Using the lr2e-5 side of your race of learning_rate.' in h.labels('recommend')
        h.click(h.button('Undo', 'recommend'))
        await wait_for(lambda: h.state.rec is before, what='back to the recommendation')
        assert not any(t.startswith('Using the') for t in h.labels('recommend'))
    env(scenario)


def test_undo_of_a_side_and_recommend_again_clears_it(env):
    async def scenario(h):
        races.record(mine(h))
        await recommend_klein(h)
        before = h.state.rec
        await wait_for(lambda: side_buttons(h), what='the button')
        h.click(side_buttons(h)[0])
        await wait_for(lambda: h.open_dialogs(), what='the confirm')
        h.click(h.dialog_button('Use this side'))
        await wait_for(lambda: h.state.rec is not before, what='the side')
        h.click(h.button('Undo', 'recommend'))  # there is no history here: the row does not need it
        await wait_for(lambda: h.state.rec is before, what='undone')
        h.click(side_buttons(h)[0])
        await wait_for(lambda: h.open_dialogs(), what='the confirm')
        h.click(h.dialog_button('Use this side'))
        await wait_for(lambda: h.state.rec is not before, what='the side again')
        h.click(h.button('Recommend settings', 'recommend'))
        await wait_for(lambda: not any(t.startswith('Using the') for t in h.labels('recommend')), what='cleared')
    env(scenario)


# ---------------------------------------------------------------------------------------------------------------------
# the Runs tab
# ---------------------------------------------------------------------------------------------------------------------

async def open_first(h, base, name='race_a'):
    select = await find_runs(h, base)
    select.set_value(str(base / name))
    await wait_for(lambda: 'Race verdict' in h.labels('runs'), what='the run page')


def test_the_runs_tab_joins_both_seeds_and_saves_the_outcome(env):
    async def scenario(h):
        base = h.tmp / 'runs'
        two(base)
        await open_first(h, base)
        labels = h.labels('runs')
        assert not any('race again on seed' in t for t in labels), 'the other seed is already there'
        assert 'Both seeds' in labels and race.DISAGREE in labels and '+20.0' in labels and '+16.0' in labels
        assert 'lr2e-5 is ahead of current on both seeds.' in labels
        assert runs_page.OUTCOME_SAVED_LINE in labels and runs_page.PRELIMINARY_LINE not in labels
        (saved,) = races.load().values()
        assert saved['outcome']['ahead'] == ['lr2e-5']
    env(scenario)


def test_an_unfinished_second_seed_is_preliminary_and_not_saved(env):
    async def scenario(h):
        base = h.tmp / 'runs'
        two(base, done=False)
        await open_first(h, base)
        assert runs_page.PRELIMINARY_LINE in h.labels('runs') and races.load() == {}
    env(scenario)


def test_a_race_without_a_pair_has_no_card(env):
    async def scenario(h):
        base = h.tmp / 'runs'
        write_run(base, 'race_a', SCORES[42])
        write_run(base, 'maria', SCORES[1234], seed=1234, trigger='maria', folder='/data/maria')
        await open_first(h, base)
        assert 'Both seeds' not in h.labels('runs')
    env(scenario)


# ---------------------------------------------------------------------------------------------------------------------
# review fixes: stopped races, two people, the named seed, the newest race, the compared value
# ---------------------------------------------------------------------------------------------------------------------

def stopped_run(base, name, last, **kwargs):
    """A race the user stopped: the trainer writes done: true for it too."""
    path = write_run(base, name, {}, **kwargs)
    lines = [json.dumps({'step': step, 'racer': racer, 'combined_norm_ema': value, 'face_norm': value})
             for racer, value in SCORES[kwargs.get('seed', 42)].items() for step in (last - 100, last)]
    (path / 'likeness.jsonl').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return path


def joined(path, real):
    return runs_page.both_seeds(runs.load_run(path), [], real)


def test_a_stopped_race_is_not_final_and_not_stored(home, real):
    a = stopped_run(home / 'runs', 'race_a', 600, probe_every=200)
    stopped_run(home / 'runs', 'race_a_s2', 600, seed=1234, probe_every=200)
    info = joined(a, real)
    assert not info['joint'].final and not info['saved'] and races.load() == {}
    assert info['reason'] == 'Seed 42 only reached step 600 of 1000; seed 1234 only reached step 600 of 1000.'
    # one whole probe interval short is short too; less than one is not
    b = stopped_run(home / 'more', 'race_a', 800, probe_every=200)
    stopped_run(home / 'more', 'race_a_s2', 801, seed=1234, probe_every=200)
    assert joined(b, real)['reason'] == 'Seed 42 only reached step 800 of 1000.'


def test_two_people_are_never_paired(home):
    elena = other('a', folder='/data/elena/10_ohwx woman', trigger='ohwx')
    maria = other('b', seed=1234, folder='/data/maria/10_ohwx woman', trigger='ohwx')
    assert race.pair_of(elena, [maria]) is None
    assert race.pair_of(elena, [maria], lambda o: True) is None, 'an entry does not join two folders of this PC'
    same = other('c', seed=1234, folder='\\Data\\Elena\\10_OHWX woman\\', trigger='ohwx')
    assert race.pair_of(elena, [same]) is same, 'case, slashes and a trailing slash do not count'
    vast = other('d', folder='datasets/10_ohwx woman', trigger='ohwx')
    twin = other('e', seed=1234, folder='datasets/10_ohwx woman', trigger='ohwx')
    assert race.pair_of(vast, [twin]) is twin
    assert race.pair_of(vast, [other('f', seed=1234, folder='datasets/anna', trigger='ohwx')]) is None


def test_a_local_and_a_vast_run_pair_only_with_an_entry_of_both_jobs(home, real):
    a = write_run(home / 'runs', 'race_a', SCORES[42])
    write_run(home / 'runs', 'race_a_s2', SCORES[1234], seed=1234, folder='datasets/elena')
    assert joined(a, real) is None
    races.record(entry())
    assert joined(a, real)['saved']


def test_the_same_trigger_with_other_folders_is_another_person(env):
    async def scenario(h):
        races.record(mine(h, folders=['/data/maria/myphotos']))
        await recommend_klein(h)
        await wait_for(lambda: any(t.startswith('Your race on another person') for t in h.labels('recommend')),
                       what='the line')
        assert not side_buttons(h)
    env(scenario)


def test_the_run_an_entry_names_is_the_only_pair(home, real):
    base = home / 'runs'
    a = write_run(base, 'race_a', SCORES[42])
    write_run(base, 'old_s2', SCORES[1234], seed=1234)
    key = races.record(entry(seeds={'42': {'job': 'race_a', 'queued': True},
                                    '1234': {'job': 'new_s2', 'queued': True}}))
    info = joined(a, real)
    assert info['joint'] is None and 'job new_s2' in info['reason']
    write_run(base, 'new_s2', SCORES[1234], seed=1234, done=False)
    info = joined(a, real)
    assert info['other'].name == 'new_s2' and not info['joint'].final and 'outcome' not in races.load()[key]


def test_without_an_entry_the_nearest_run_is_the_pair_not_the_first_finished(home, real):
    base = home / 'runs'
    a = write_run(base, 'race_a', SCORES[42])
    old = write_run(base, 'old_s2', SCORES[1234], seed=1234)
    near = write_run(base, 'near_s2', SCORES[1234], seed=1234, done=False)
    now = (a / 'config.yaml').stat().st_mtime
    os.utime(old / 'config.yaml', (now - 5000, now - 5000))
    os.utime(near / 'config.yaml', (now + 10, now + 10))
    info = joined(a, real)
    assert info['other'] == near and not info['joint'].final and races.load() == {}


def test_the_newest_race_wins_not_the_one_opened_last(home):
    newer = races.record(entry(outcome=outcome('elena')))
    older = races.record(entry(outcome=outcome('elena')))
    races.store.change(lambda data: data[older].update(time=data[newer]['time'] - 100))
    found, _ = races.latest(races.load(), MODEL, 'learning_rate', 'elena', ['/data/elena'])
    assert found['time'] == races.load()[newer]['time']


def test_a_side_compared_with_another_value_has_no_button(env):
    async def scenario(h):
        races.record(mine(h, current=3e-5))
        await recommend_klein(h)
        await wait_for(lambda: any(t.endswith('It was compared with 3e-05, not with your current 5e-05.')
                                   for t in h.labels('recommend')), what='the line')
        assert not side_buttons(h)
    env(scenario)


def test_a_result_with_no_verdict_is_not_stored_and_says_why(env):
    async def scenario(h):
        base = h.tmp / 'runs'
        write_run(base, 'race_a', SCORES[42])
        write_run(base, 'race_a_s2', {k: v for k, v in SCORES[1234].items() if k != 'current'}, seed=1234)
        await open_first(h, base)
        labels = h.labels('runs')
        assert ('Not saved: no row can be judged, because the current row has no score to compare with on seed 1234.'
                in labels)
        assert runs_page.OUTCOME_SAVED_LINE not in labels and races.load() == {}
    env(scenario)


# ---------------------------------------------------------------------------------------------------------------------
# review fixes: the pending second seed and unclear queue results
# ---------------------------------------------------------------------------------------------------------------------

def held(h, age_days=0.0, queue='local', **extra):
    """A queued race whose second seed was not: its entry and saved config, as an earlier session left them."""
    config = cfg(seed=1234, job='held_s2', folder=str(h.tmp / 'myphotos'))
    path = h.tmp / 'export' / 'held_s2.yaml'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config), encoding='utf-8')
    key = races.record(entry(folders=[str(h.tmp / 'myphotos')], race_job='held', queue=queue, config2=str(path),
                             config2_sha=races.fingerprint(config),
                             seeds={'42': {'job': 'held', 'queued': True},
                                    '1234': {'job': 'held_s2', 'queued': False}}, **extra))
    races.store.change(lambda data: data[key].update(time=time.time() - age_days * 86400))
    return key, path


def test_a_pending_second_seed_is_read_back_and_queued(env):
    with_trainer(env, env.tmp)
    q = Queue((True, 'Queued late.'))
    env.monkeypatch.setattr(bridge, 'queue_local', q)
    key, _path = held(SimpleNamespace(tmp=env.tmp))

    async def scenario(h):
        await wait_for(lambda: pending_buttons(h), what='the button')
        h.click(pending_buttons(h)[0])
        await wait_for(lambda: 'Queued late.' in text_of(h), what='queued')
        await wait_for(lambda: races.load()[key]['seeds']['1234']['queued'], what='the record')
        assert q.calls == ['held_s2'] and not pending_buttons(h)
    env(scenario)


def test_dismiss_is_recorded(env):
    key, _path = held(SimpleNamespace(tmp=env.tmp))

    async def scenario(h):
        await wait_for(lambda: pending_buttons(h), what='the button')
        h.click(h.button('Dismiss', 'recommend'))
        await wait_for(lambda: races.load()[key].get('dismissed'), what='the record')
        assert not pending_buttons(h) and races.pending_seconds() == {}
    env(scenario)


def test_only_recent_queued_races_with_their_config_are_read_back(home):
    h = SimpleNamespace(tmp=home)
    old, _ = held(h, age_days=15)
    assert races.pending_seconds() == {}
    key, path = held(h)
    assert list(races.pending_seconds()) == [key]
    path.write_text(yaml.safe_dump(cfg(seed=1234, folder='/data/maria')), encoding='utf-8')
    assert races.pending_seconds() == {}, 'the file holds another race now'
    path.unlink()
    assert races.pending_seconds() == {}
    races.races_path().unlink()
    held(h, queue='save')
    assert races.pending_seconds() == {}, 'a save action never leaves a seed to queue'


def test_a_new_attempt_that_fails_keeps_the_pending_seed(env):
    with_trainer(env, env.tmp)
    q = Queue((True, 'Queued.'), (False, 'The queue said no.'))
    env.monkeypatch.setattr(bridge, 'queue_local', q)

    async def scenario(h):
        await queue_both(h)
        await wait_for(lambda: pending_buttons(h), what='the button')
        await open_race(h)
        h.click(h.dialog_button('Queue locally'))
        await wait_for(lambda: len(q.calls) == 3, what='the second attempt')
        await settle(0.2)
        assert len(pending_buttons(h)) == 1
    env(scenario)


def test_an_unclear_second_seed_is_confirmed_before_a_second_try(env):
    with_trainer(env, env.tmp)
    q = Queue((True, 'Queued.'), bridge.QueueResult(False, 'Timed out.', unclear=True), (True, 'Queued late.'))
    env.monkeypatch.setattr(bridge, 'queue_local', q)

    async def scenario(h):
        await queue_both(h)
        await wait_for(lambda: pending_buttons(h), what='the button')
        assert recommend_page.MAYBE_QUEUED_LINE in text_of(h)
        assert next(iter(races.load().values()))['seeds']['1234']['unclear']
        h.click(pending_buttons(h)[0])
        await wait_for(lambda: h.open_dialogs(), what='the confirm')
        h.click(h.dialog_button('Cancel'))
        await settle(0.2)
        assert len(q.calls) == 2 and pending_buttons(h)
        h.click(pending_buttons(h)[0])
        await wait_for(lambda: h.open_dialogs(), what='the confirm')
        h.click(h.dialog_button(recommend_page.QUEUE_AGAIN_BUTTON))
        await wait_for(lambda: len(q.calls) == 3, what='the second try')
    env(scenario)


def test_an_unclear_first_seed_is_confirmed_before_a_second_try(env):
    with_trainer(env, env.tmp)
    q = Queue(bridge.QueueResult(False, 'Timed out.', unclear=True))
    env.monkeypatch.setattr(bridge, 'queue_local', q)

    async def scenario(h):
        await queue_both(h)
        await wait_for(lambda: recommend_page.MAYBE_QUEUED_LINE in text_of(h), what='the line')
        await open_race(h)
        h.click(h.dialog_button('Queue locally'))
        await wait_for(lambda: recommend_page.MAYBE_QUEUED_LINE in h.dialog_labels(), what='the confirm')
        h.click(h.dialog_button('Cancel'))
        await settle(0.2)
        assert q.calls == [JOB]
    env(scenario)


def test_the_first_seed_is_recorded_before_the_second_is_queued(env):
    with_trainer(env, env.tmp)
    q = Queue((True, 'Queued.'))
    env.monkeypatch.setattr(bridge, 'queue_local', q)
    seen = []

    async def scenario(h):
        q.on_call = lambda: seen.append([e['seeds'] for e in races.load().values()])
        await queue_both(h)
        await wait_for(lambda: len(q.calls) == 2, what='both')
        ((during,),) = seen[1:]
        assert during['42']['queued'] and not during['1234']['queued'] and during['1234']['unclear']
    env(scenario)


def test_a_queue_timeout_is_unclear_and_a_refusal_is_not(tmp_path, monkeypatch):
    inst = SimpleNamespace(root=tmp_path, python=Path('python'), has_venv=True)
    script = tmp_path / 'scripts' / 'vast' / 'rulz_fleet.py'
    script.parent.mkdir(parents=True)
    script.write_text('', encoding='utf-8')
    for code, text, unclear in ((-1, 'Timed out after 60 s.', True), (1, '{"ok": false, "message": "no"}', False),
                                (-2, 'Could not start python', False)):
        monkeypatch.setattr(bridge, '_run', lambda *a, code=code, text=text: (code, text))
        assert bridge.queue_local(inst, tmp_path / 'c.yaml', 'x').unclear is unclear
        assert bridge.queue_vast(inst, tmp_path / 'c.yaml', 'j', []).unclear is unclear


def test_vast_keeps_the_name_the_run_got(monkeypatch):
    monkeypatch.setattr(bridge, 'queue_vast', lambda *a: bridge.QueueResult(True, 'Queued.', 'job_2'))
    result = asyncio.run(common.queue_vast(None, Path('c.yaml'), 'job', []))
    assert result.job == 'job_2'


def test_the_runs_tab_says_when_the_named_seed_is_missing(env):
    async def scenario(h):
        races.record(entry())
        base = h.tmp / 'runs'
        write_run(base, 'race_a', SCORES[42])
        await open_first(h, base)
        labels = h.labels('runs')
        assert 'The run of seed 1234 (job race_a_s2) was not found.' in labels and runs_page.PRELIMINARY_LINE in labels
    env(scenario)


# ---------------------------------------------------------------------------------------------------------------------
# review fixes: the same person behind a link or on vast.ai, and a changed second-seed file
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.skipif(sys.platform.startswith('win'), reason='making a symlink needs a privilege on Windows')
def test_a_folder_scanned_through_a_link_is_the_same_person(env):
    (env.tmp / 'real').mkdir()
    (env.tmp / 'real' / 'myphotos').symlink_to(env.tmp / 'myphotos', target_is_directory=True)

    async def scenario(h):
        await recommend_klein(h)
        h.state.scan.folders = [h.tmp / 'real' / 'myphotos']  # as a scan of the linked path leaves it
        races.record(mine(h))
        for fn in h.state.on_races_changed:
            fn()
        await wait_for(lambda: any(t.startswith('Your race on this person') for t in h.labels('recommend')),
                       what='the line')
        assert not any(t.startswith('Your race on another person') for t in h.labels('recommend'))
    env(scenario)


def test_a_vast_only_result_is_not_called_another_person(home, real):
    a = runs.load_run(write_run(home, 'a', SCORES[42], folder='datasets/elena'))
    b = runs.load_run(write_run(home, 'b', SCORES[1234], seed=1234, folder='datasets/elena'))
    assert races.save_outcome(real, [a, b], race.joint_verdict(race.race_verdict(a), race.race_verdict(b)))
    data = races.load()
    found, same = races.latest(data, MODEL, 'learning_rate', 'elena', ['/data/elena'])
    assert same is None and races.line(found, same) == (
        'Your race on vast.ai (2 seeds): lr2e-5 ahead of 5e-05 by 20.0 and 16.0 points; '
        'the seeds disagree about lr1e-4. The app cannot tell if it was this person.')
    assert races.latest(data, MODEL, 'learning_rate', 'elena', ['/data/maria'])[1] is False
    assert races.latest(data, MODEL, 'learning_rate', 'maria', ['/data/elena'])[1] is False
    races.record(entry(outcome=outcome('elena')))
    assert races.latest(races.load(), MODEL, 'learning_rate', 'elena', ['/data/elena'])[1] is True


def test_a_second_seed_file_with_other_settings_is_not_offered(home):
    key, path = held(SimpleNamespace(tmp=home))
    assert list(races.pending_seconds()) == [key]
    changed = yaml.safe_load(path.read_text(encoding='utf-8'))
    changed['steps'] = 3000
    path.write_text(yaml.safe_dump(changed), encoding='utf-8')
    assert races.pending_seconds() == {}


def test_a_second_seed_file_changed_after_the_page_loaded_is_not_queued(env):
    with_trainer(env, env.tmp)
    q = Queue((True, 'Queued.'))
    env.monkeypatch.setattr(bridge, 'queue_local', q)
    key, path = held(SimpleNamespace(tmp=env.tmp))

    async def scenario(h):
        await wait_for(lambda: pending_buttons(h), what='the button')
        changed = yaml.safe_load(path.read_text(encoding='utf-8'))
        changed['learning_rate'] = 9e-5
        path.write_text(yaml.safe_dump(changed), encoding='utf-8')
        h.click(pending_buttons(h)[0])
        await wait_for(lambda: recommend_page.SEED_FILE_LINE in text_of(h), what='the line')
        assert q.calls == [] and not races.load()[key]['seeds']['1234']['queued']
    env(scenario)


def test_the_second_seed_of_a_queued_race_is_read_back_from_its_own_file(env):
    with_trainer(env, env.tmp)
    env.monkeypatch.setattr(bridge, 'queue_local', Queue((True, 'Queued.'), (False, 'The queue said no.')))

    async def scenario(h):
        await queue_both(h)
        await wait_for(lambda: pending_buttons(h), what='the button')
        assert len(races.pending_seconds()) == 1, 'the fingerprint fits the file as written'
    env(scenario)


<<<<<<< HEAD
# ---------------------------------------------------------------------------------------------------------------------
# two people with the same trigger word and model, so the same race job name
# ---------------------------------------------------------------------------------------------------------------------

def dataset(tmp, name):
    folder = tmp / name
    folder.mkdir()
    Image.new('RGB', (32, 40), 'blue').save(folder / 'one.png')
    (folder / 'one.txt').write_text('myphotos, portrait', encoding='utf-8')
    return folder


def saved_person(folder):
    people.remember({'folders': [str(folder)], 'trigger': 'myphotos', 'model': MODEL, 'variant': '',
                     'goal': 'balanced', 'focus': 'face_body', 'target': 'local', 'vram_gb': 24.0, 'base_config': ''})


async def pick(h, folder):
    def box():
        return h.field('Person', ui.select, 'recommend')

    def key():
        return next((k for k, e in people.read()[0].items() if e['folders'] == [str(folder)]), None)

    await wait_for(lambda: key() in box().options, what='the list')
    box().set_value(None)
    box().set_value(key())
    await wait_for(lambda: h.state.folders == [folder], what='the scan of the picked person')
    await settle()


async def recommend_again(h):
    h.click(h.button('Recommend settings', 'recommend'))
    await wait_for(lambda: h.state.rec is not None, what='the recommendation')
    await settle()


async def race_with_second(h, button):
    await open_race(h)
    dialog_boxes(h)[recommend_page.RACE_SECOND_LINE].set_value(True)
    h.click(h.dialog_button(button))


async def answer_replace(h, name, button):
    await wait_for(lambda: f'Replace {name}.yaml?' in h.dialog_labels(), what=f'the question about {name}')
    h.click(h.dialog_button(button))
    await wait_for(lambda: f'Replace {name}.yaml?' not in h.dialog_labels(), what='the question to close')


def test_another_person_picked_while_seed_one_is_queueing_leaves_no_silent_replace(env):
    with_trainer(env, env.tmp)
    hold = threading.Event()
    q = Queue((True, 'Queued.'))
    q.on_call = lambda: hold.wait(10) if len(q.calls) == 1 else None
    env.monkeypatch.setattr(bridge, 'queue_local', q)
    b = dataset(env.tmp, 'bea')
    saved_person(b)

    async def scenario(h):
        await queue_both(h)
        await wait_for(lambda: len(q.calls) == 1, what='seed 1 on its way')
        await pick(h, b)
        hold.set()
        await wait_for(lambda: recommend_page.SWITCHED_FAILED_LINE in h.notices(), what='the export to end')
        first = export_file(h, JOB + '_s2').read_text(encoding='utf-8')
        await recommend_again(h)
        await race_with_second(h, 'Save race config')
        await answer_replace(h, JOB, 'Replace')
        await answer_replace(h, JOB + '_s2', 'Cancel')
        assert export_file(h, JOB + '_s2').read_text(encoding='utf-8') == first
    env(scenario)


def test_the_same_job_name_for_other_datasets_keeps_the_waiting_seed(env):
    with_trainer(env, env.tmp)
    q = Queue((True, 'Queued.'), (False, 'The queue said no.'), (True, 'Queued.'))
    env.monkeypatch.setattr(bridge, 'queue_local', q)
    b = dataset(env.tmp, 'bea')
    saved_person(b)

    async def scenario(h):
        await queue_both(h)
        await wait_for(lambda: pending_buttons(h), what='the button')
        ((key_a, saved),) = races.load().items()
        a = Path(saved['folders'][0])
        first = export_file(h, JOB + '_s2').read_text(encoding='utf-8')
        await pick(h, b)
        await recommend_again(h)
        await race_with_second(h, 'Queue locally')
        await answer_replace(h, JOB, 'Replace')
        await answer_replace(h, JOB + '_s2', 'Cancel')
        await wait_for(lambda: len(races.load()) == 2 and pending_buttons(h), what="bea's record")
        assert not races.load()[key_a].get('dismissed') and key_a in races.pending_seconds()
        await pick(h, a)
        (btn,) = pending_buttons(h)
        h.click(btn)
        await wait_for(lambda: races.load()[key_a]['seeds']['1234']['queued'], what='the record')
        assert q.calls == [JOB, JOB + '_s2', JOB, JOB + '_s2']
        assert export_file(h, JOB + '_s2').read_text(encoding='utf-8') == first
    env(scenario)


def test_queueing_a_waiting_seed_from_its_file_leaves_no_silent_replace(env):
    with_trainer(env, env.tmp)
    q = Queue((True, 'Queued.'), (False, 'The queue said no.'))
    env.monkeypatch.setattr(bridge, 'queue_local', q)
    b = dataset(env.tmp, 'bea')

    async def scenario(h):
        await queue_both(h)
        await wait_for(lambda: pending_buttons(h), what='the button')
        first = export_file(h, JOB + '_s2').read_text(encoding='utf-8')
        h.field('Dataset folders', ui.textarea, 'recommend').set_value(str(b))  # by hand: the waiting seed stays on view
        h.click(h.button('Scan folders', 'recommend'))
        await wait_for(lambda: h.state.folders == [b], what='the scan')
        h.click(pending_buttons(h)[0])
        await wait_for(lambda: len(q.calls) == 3, what='the try')
        await settle()
        await recommend_again(h)
        await race_with_second(h, 'Save race config')
        await answer_replace(h, JOB, 'Replace')
        await answer_replace(h, JOB + '_s2', 'Cancel')
        assert export_file(h, JOB + '_s2').read_text(encoding='utf-8') == first
    env(scenario)


def test_waiting_seeds_of_one_job_name_and_other_datasets_are_told_apart(home):
    key_a, _ = held(SimpleNamespace(tmp=home))
    folder = str(home / 'bea')
    config = cfg(seed=1234, job='held_s2', folder=folder)
    path = home / 'export' / 'bea_s2.yaml'
    path.write_text(yaml.safe_dump(config), encoding='utf-8')
    key_b = races.record(entry(folders=[folder], race_job='held', queue='local', config2=str(path),
                               config2_sha=races.fingerprint(config),
                               seeds={'42': {'job': 'held', 'queued': True},
                                      '1234': {'job': 'held_s2', 'queued': False}}))
    assert set(races.pending_seconds()) == {key_a, key_b}
    races.dismiss_job('held', [folder])
    assert list(races.pending_seconds()) == [key_a]


def test_two_waiting_cards_of_one_job_name_say_their_dataset(env):
    with_trainer(env, env.tmp)
    q = Queue((True, 'Queued.'), (False, 'No.'), (True, 'Queued.'), (False, 'No.'))
    env.monkeypatch.setattr(bridge, 'queue_local', q)
    b = dataset(env.tmp, 'bea')

    async def scenario(h):
        await queue_both(h)
        await wait_for(lambda: pending_buttons(h), what='the button')
        h.field('Dataset folders', ui.textarea, 'recommend').set_value(str(b))
        h.click(h.button('Scan folders', 'recommend'))
        await wait_for(lambda: h.state.folders == [b], what='the scan')
        await recommend_again(h)
        await race_with_second(h, 'Queue locally')
        await answer_replace(h, JOB, 'Replace')
        await answer_replace(h, JOB + '_s2', 'Replace')
        await wait_for(lambda: len(pending_buttons(h)) == 2, what='both waiting')
        for folder in (env.tmp / 'myphotos', b):
            line = f'Race {JOB} ({folder}): seed 42 is queued, seed 1234 is not.'
            assert line in h.labels('recommend')
    env(scenario)


@pytest.mark.parametrize('kind', ['symlink', 'nested', 'relative'])
def test_racing_again_removes_the_waiting_card_however_the_folder_is_typed(env, kind):
    with_trainer(env, env.tmp)
    q = Queue((True, 'Queued.'), (False, 'The queue said no.'), (True, 'Queued.'))
    env.monkeypatch.setattr(bridge, 'queue_local', q)

    async def scenario(h):
        await recommend_klein(h)
        real = h.state.folders[0]
        if kind == 'symlink':
            link = env.tmp / 'link'
            try:
                link.symlink_to(real, target_is_directory=True)
            except OSError:
                pytest.skip('links need a right this account lacks')
            typed = [str(link)]
        elif kind == 'nested':
            (real / 'sub').mkdir()
            Image.new('RGB', (32, 40)).save(real / 'sub' / 'a.png')
            typed = [str(real), str(real / 'sub')]
        else:
            env.monkeypatch.chdir(real.parent)
            typed = [real.name]
        h.field('Dataset folders', ui.textarea, 'recommend').set_value('\n'.join(typed))
        h.click(h.button('Scan folders', 'recommend'))
        await wait_for(lambda: [str(f) for f in h.state.folders] == typed, what='the scan')
        await settle()
        h.click(h.button('Recommend settings', 'recommend'))
        await wait_for(lambda: h.state.rec is not None, what='the recommendation')
        await settle()
        await open_race(h)
        dialog_boxes(h)[recommend_page.RACE_SECOND_LINE].set_value(True)
        h.click(h.dialog_button('Queue locally'))
        await wait_for(lambda: pending_buttons(h), what='the waiting card')
        await settle()
        await open_race(h)
        h.click(h.dialog_button('Queue locally'))
        await wait_for(lambda: len(q.calls) == 3, what='the second race')
        await settle()
        assert not pending_buttons(h)
    env(scenario)
=======
@pytest.mark.parametrize('config', ['raise ImportError("broken")',
                                    'class TrainConfig:\n    @staticmethod\n    def load(p):\n'
                                    '        raise ValueError("face_refs folder not found")\n'])
def test_a_queue_the_trainer_refused_is_not_unclear(tmp_path, config):
    root = tmp_path / 'trainer'
    (root / 'rulztrainer').mkdir(parents=True)
    (root / 'rulztrainer' / '__init__.py').write_text('', encoding='utf-8')
    (root / 'rulztrainer' / 'config.py').write_text(config + '\n', encoding='utf-8')
    (tmp_path / 'c.yaml').write_text('job_name: a\n', encoding='utf-8')
    inst = SimpleNamespace(root=root, python=Path(sys.executable), version='9.9', has_venv=True)
    result = bridge.queue_local(inst, tmp_path / 'c.yaml', 'x')
    assert result[0] is False and result.unclear is False
    assert ('broken' in result[1]) or ('face_refs folder not found' in result[1])
>>>>>>> claude/optimizer-0.44.0
