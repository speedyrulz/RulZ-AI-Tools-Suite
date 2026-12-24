"""Hints from your runs of other people (otherpeople.py) and the recipe of one of their runs on the Recommend tab."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from nicegui import ui

from rulz_optimizer import _trainer_helper as helper
from rulz_optimizer import advisor, bridge, marks, otherpeople, yourruns
from rulz_optimizer.recommend import Goals, recommend
from rulz_optimizer.ui import recommend_page
from test_audit_2026_12_ui import env, recommend_ready, wait_for, with_trainer  # noqa: F401 (env is a fixture)
from test_ui_new_look import common_switch
from test_yourruns import hist, run

PAGE = ('elena', ['C:/data/elena_photos'])


def person(rid, name, **kwargs):
    """A run of `name`: its own trigger and dataset folder."""
    return run(rid, trigger=name, datasets=(f'{name}_photos',), **kwargs)


def marked(*good, bad=()):
    return {**{i: {'mark': 'good'} for i in good}, **{i: {'mark': 'bad'} for i in bad}}


def cfg(**extra):
    return {'optimizer': 'adamw', 'learning_rate': 1e-4, 'lora_rank': 32, 'lora_alpha': 32.0, 'network_type': 'lora',
            **extra}


def collect(runs, saved, page=PAGE):
    return otherpeople.collect(hist(*runs), saved, 'krea2', *page)


def by_key(pool, current=None):
    return {(h.key, h.value): h for h in otherpeople.hints(pool, current or cfg(lora_rank=16))}


def test_a_hint_needs_two_other_people_and_counts_a_person_once():
    many = [person(f'a{i}', 'anna', config=cfg()) for i in range(10)]
    pool = collect(many, marked(*[r['id'] for r in many]))
    assert otherpeople.hints(pool, cfg()) == []
    assert 'at least 2 other people' in otherpeople.missing_text(pool)
    pool = collect(many + [person('b', 'bea', config=cfg())], marked('b', *[r['id'] for r in many]))
    rank = by_key(pool)['lora_rank', 32]
    assert (rank.good_people, rank.good_runs, rank.bad_runs) == (2, 11, 0) and not rank.agrees
    assert otherpeople.line(rank) == ('lora_rank 32: Good for 2 people (11 runs), Bad for none. The recommendation has '
                                      '16. Only runs with network_type lora, as recommended.')


def test_no_hint_when_as_common_in_bad_runs_and_ok_marks_do_not_count():
    runs = [person(n, n, config=cfg()) for n in ('anna', 'bea', 'cora')]
    assert otherpeople.hints(collect(runs, marked('anna', 'bea', bad=('cora',))), cfg()) == []
    saved = {**marked('anna'), 'bea': {'mark': 'ok'}}
    assert otherpeople.hints(collect(runs, saved), cfg()) == []
    runs.append(person('dora', 'dora', config=cfg(lora_rank=8, lora_alpha=8.0)))
    rank = by_key(collect(runs, marked('anna', 'bea', bad=('cora', 'dora'))))['lora_rank', 32]
    assert otherpeople.line(rank).startswith('lora_rank 32: Good for 2 people (2 runs), Bad for 1 (1 run).')


def test_the_person_on_the_page_is_left_out():
    runs = [person('anna', 'anna', config=cfg()),
            run('x1', trigger='elena', datasets=('elena_photos',), config=cfg()),
            run('x2', trigger='ohwx', datasets=('10_elena_photos',), config=cfg()),  # a new trigger, the same photos
            run('x3', trigger='elena', datasets=('elena_photos_1a2b3c4d',), config=cfg()),  # a vast copy
            run('x4', trigger='elena', datasets=(), config=cfg())]
    pool = collect(runs, marked('anna', 'x1', 'x2', 'x3', 'x4'))
    assert [r.run.id for r in pool.runs] == ['anna']


def test_a_shared_trigger_does_not_merge_people_but_repeat_folders_are_one_person():
    a = run('a', trigger='ohwx', datasets=('anna',), config=cfg())
    b = run('b', trigger='ohwx', datasets=('bea',), config=cfg())
    again = run('c', trigger='ohwx', datasets=('10_anna',), config=cfg())
    assert collect([a, again], marked('a', 'c')).people('good') == 1
    assert collect([a, b, again], marked('a', 'b', 'c')).people('good') == 2
    # a generic folder name alone does not name anybody: the trigger tells them apart
    g = [run(n, trigger=n, datasets=('images',), config=cfg()) for n in ('anna', 'bea')]
    assert collect(g, marked('anna', 'bea')).people('good') == 2


def test_a_trigger_that_names_the_person_joins_renamed_folders():
    old = [run(n, trigger='elena', datasets=(n,), config=cfg()) for n in ('elena_one', 'elena_two')]
    pool = collect(old, marked('elena_one', 'elena_two'), page=('elena', ['C:/d/elena_three']))
    assert pool.runs == []
    assert collect(old, marked('elena_one', 'elena_two'), page=('zed', [])).people('good') == 1
    # a version number alone is no other person, with or without a trigger
    v = [run(n, trigger='', datasets=(n,), config=cfg()) for n in ('mia_v1', 'mia_v2')]
    assert collect(v, marked('mia_v1', 'mia_v2')).people('good') == 1


def test_an_unmarked_run_links_the_folders_of_one_person():
    runs = [run('old', trigger='ohwx', datasets=('elena_old',), config=cfg()),
            run('link', trigger='ohwx', datasets=('elena_old', 'elena_new'), config={}, arch='other')]
    assert collect(runs, marked('old'), page=('elena', ['C:/d/elena_new'])).runs == []


@pytest.mark.parametrize('shared', ['closeups', 'portraits', 'close-up', 'half body', 'reg', 'women', 'men',
                                    'selfies', 'bodyshots', 'hires', 'hi-res', 'backgrounds', 'sharp',
                                    'regularization', 'class', 'classes', 'females', 'candids', 'poses'])
def test_a_common_subfolder_name_does_not_join_people(shared):
    names = ('anna', 'bea', 'cora')
    runs = [run(n, trigger=n, datasets=(f'{n}_set', shared), config=cfg()) for n in names]
    assert collect(runs, marked(*names), page=('zed', [])).people('good') == 3
    assert collect(runs, marked(*names), page=('elena', ['C:/d/elena_set', f'C:/d/{shared}'])).people('good') == 3


def test_one_trigger_written_two_ways_is_compared_the_same_from_both_sides():
    spaced, joined = otherpeople._identity('ohwx woman', ['anna']), otherpeople._identity('ohwxwoman', ['bea'])
    assert otherpeople._same_person(spaced, joined) == otherpeople._same_person(joined, spaced)
    runs = [run('a', trigger='ohwx woman', datasets=('anna',), config=cfg()),
            run('b', trigger='ohwxwoman', datasets=('bea',), config=cfg())]
    assert collect(runs[:1], marked('a'), page=('ohwxwoman', ['C:/d/cora'])).people('good') == 1
    for ordered in (runs, runs[::-1]):
        assert collect(ordered, marked('a', 'b'), page=('zed', [])).people('good') == 2


def joint(rid, *folders, trigger='ohwx', **kwargs):
    """A run trained on several folders at once."""
    return run(rid, trigger=trigger, datasets=folders, **{'config': cfg(), **kwargs})


def ids(pool):
    return sorted(r.run.id for r in pool.runs)


def test_a_run_of_two_people_does_not_join_them_and_is_not_used():
    solo = [person('anna', 'anna', config=cfg()), person('bea', 'bea', config=cfg())]
    both = joint('both', 'anna_photos', 'bea_photos', trigger='anna')
    pool = collect(solo + [both], marked('anna', 'bea', 'both'), page=('zed', []))
    assert ids(pool) == ['anna', 'bea'] and pool.people('good') == 2
    assert sorted(r.id for r in otherpeople.recipe_runs(pool)) == ['anna', 'bea']
    assert pool.several_people == 1
    said = '1 marked run has dataset folders that may hold more than one person and is not counted.'
    assert said in otherpeople.skipped_text(pool)
    # unmarked, of another model, and solo runs under a shared trigger
    g = [run(n, trigger='ohwx', datasets=(f'{n}_photos',), config=cfg()) for n in ('anna', 'bea')]
    link = joint('link', 'anna_photos', 'bea_photos', config={}, arch='other')
    pool = collect(g + [link], marked('anna', 'bea'), page=('zed', []))
    assert pool.people('good') == 2 and pool.several_people == 0


@pytest.mark.parametrize('folders', [('anna_face', 'anna_body'), ('anna', '10_anna2'), ('anna_face', 'closeups')])
def test_several_folders_of_one_person_are_still_joined(folders):
    runs = [run(n, trigger='ohwx', datasets=(f,), config=cfg()) for n, f in zip('ab', folders)]
    runs.append(joint('both', *folders))
    pool = collect(runs, marked('a', 'b', 'both'), page=('zed', []))
    assert ids(pool) == ['a', 'b', 'both'] and pool.people('good') == 1 and pool.several_people == 0


def test_the_triggers_of_the_datasets_tell_people_apart():
    def with_triggers(folders, triggers):
        entries = [{'path': f'C:/d/{f}', 'trigger': t} for f, t in zip(folders, triggers)]
        runs = [run(n, trigger='ohwx', datasets=(f,), config=cfg()) for n, f in zip('ab', folders)]
        runs.append(joint('both', *folders, trigger=triggers[0]))
        runs[-1]['triggers'] = helper._dataset_triggers({'datasets': entries})
        return collect(runs, marked('a', 'b', 'both'), page=('zed', []))

    one = with_triggers(('anna', 'holiday'), ('anna', 'anna'))
    assert one.people('good') == 1 and one.several_people == 0
    for folders in (('anna_face', 'anna_body'), ('images', 'photos')):
        two = with_triggers(folders, ('mia', 'noa'))
        assert ids(two) == ['a', 'b'] and two.several_people == 1


def test_the_trainers_history_carries_the_triggers_of_the_datasets():
    full = {**cfg(), 'trigger_word': 'mia', 'datasets': [{'path': 'C:/d/anna_beach', 'trigger': 'mia'},
                                                          {'path': 'C:/d/bea_beach', 'trigger': 'noa'}]}
    both = helper._run_entry(None, {'id': 'both', 'arch': 'krea2', 'race': True, 'config': {'race': True},
                                    'config_all': full}, {})
    assert both['triggers'] == ['mia', 'noa'] and both['datasets'] == ['anna_beach', 'bea_beach']
    runs = [run(n, trigger='ohwx', datasets=(f'{n}_beach',), config=cfg()) for n in ('anna', 'bea')]
    assert collect(runs + [both], marked('anna', 'bea'), page=('zed', [])).people('good') == 2
    assert helper._dataset_triggers({'datasets': [{'path': 'a'}, 'b']}) == helper._dataset_triggers({}) == []


@pytest.mark.parametrize('word', ['photos2', 'set1', 'pics01'])
def test_a_numbered_common_word_names_nobody(word):
    runs = [run(n, trigger='ohwx', datasets=(f'{n}_{word}',), config=cfg()) for n in ('anna', 'bea')]
    runs.append(joint('both', f'anna_{word}', f'bea_{word}'))
    pool = collect(runs, marked('anna', 'bea', 'both'), page=('zed', []))
    assert pool.people('good') == 2 and pool.several_people == 1
    alone = collect([joint('one', 'face1', 'body1', trigger='anna')], marked('one'), page=('zed', []))
    assert ids(alone) == ['one'] and alone.several_people == 0


def test_a_folder_that_may_be_the_person_on_the_page_is_left_out():
    both = joint('both', 'elena_photos', 'holiday', trigger='elena')
    cora = person('cora', 'cora', config=cfg())
    for trigger, page in (('ohwx', PAGE), ('elena', ('', ['C:/d/elena_photos'])), ('', PAGE)):
        runs = [run('h', trigger=trigger, datasets=('holiday',), config=cfg()), both, cora]
        assert ids(collect(runs, marked('h', 'cora', 'both'), page=page)) == ['cora']
    # a run with a name of its own as its trigger is that other person
    runs = [person('bea', 'bea', config=cfg()), joint('both', 'anna_photos', 'bea_photos', trigger='anna'), cora]
    assert ids(collect(runs, marked('bea', 'cora'), page=('anna', ['C:/d/anna_photos']))) == ['bea', 'cora']


def test_runs_that_cannot_be_used_are_counted():
    runs = [run('n', trigger='', datasets=(), config=cfg()), run('s', config={}, datasets=())]
    pool = collect(runs, marked('n', 's'))
    assert (pool.no_person, pool.no_settings, pool.runs) == (1, 1, [])
    text = otherpeople.missing_text(pool)
    assert 'no saved settings' in text and 'cannot be told' in text
    unknown = collect(runs, marked('n'), page=('', []))
    assert not unknown.page_known and 'cannot be told apart' in otherpeople.missing_text(unknown)


def test_learning_rate_within_the_optimizer_and_rank_within_the_network_type():
    runs = [person('anna', 'anna', config=cfg()),
            person('bea', 'bea', config=cfg(optimizer='prodigy', learning_rate=1e-4, network_type='lokr'))]
    pool = collect(runs, marked('anna', 'bea'))
    found = by_key(pool)
    assert ('learning_rate', 1e-4) not in found and ('lora_rank', 32) not in found
    assert ('optimizer', 'adamw') not in found
    runs.append(person('cora', 'cora', config=cfg()))
    found = by_key(collect(runs, marked('anna', 'bea', 'cora')))
    assert 'Only runs with optimizer adamw, as recommended.' in otherpeople.line(found['learning_rate', 1e-4])
    assert found['lora_rank', 32].good_people == 2
    assert ('learning_rate', 1e-4) not in by_key(collect(runs, marked('anna', 'bea', 'cora')), cfg(optimizer='came'))


def test_recipe_of_another_run_and_ask_ai_has_no_name():
    from rulz_optimizer.ui import common
    pool = collect([person('anna', 'anna', job='anna_v1', config=cfg())], marked('anna'))
    (source,) = otherpeople.recipe_runs(pool)
    values = yourruns.recipe(None, source)
    assert values['lora_rank'] == 32 and 'lora_rank' not in yourruns.recipe_defaults(None, source)
    k, _ = common.get_knowledge()
    rec = recommend(k, 'krea2', None, Goals(trigger='elena'))
    new = yourruns.apply_recipe(rec, values, source, 'a run of another person')
    assert new.choices['lora_rank'].origin == yourruns.OTHER_RUN
    text = advisor.build_context(k, 'krea2', rec=new)
    assert 'anna' not in text and 'Copied from another run' in text


def others(h, *names):
    return hist(*[dict(person(n, n, job=f'{n}_v1', config=cfg()), arch=h.state.model_id) for n in names])


def mark_all(*names):
    for n in names:
        marks.set_mark(n, 'good', job=f'{n}_v1')


@pytest.mark.parametrize('new_look', [False, True])
def test_hints_and_recipe_on_the_page(env, new_look):
    with_trainer(env, env.tmp)
    env.monkeypatch.setattr(bridge, 'validate', lambda inst, path: (True, 'Valid.'))

    async def scenario(h):
        env.monkeypatch.setattr(bridge, 'history_runs', lambda inst: others(h, 'annaq', 'beaq'))
        mark_all('annaq', 'beaq')
        await recommend_ready(h)
        if new_look:
            with h.state.tabs.client:
                common_switch(h, True)
            assert h.state.new
        await wait_for(lambda: recommend_page.HINTS_TITLE in h.labels('recommend'), what='the hints')
        labels = h.labels('recommend')
        assert any(t.startswith('lora_rank 32: Good for 2 people (2 runs), Bad for none.') for t in labels)
        assert not [t for t in labels if 'annaq' in t or 'beaq' in t]
        before = h.state.rec
        h.click(h.button('Use this recipe', 'recommend'))
        await wait_for(lambda: h.open_dialogs(), what='the dialog')
        said = h.dialog_labels()
        assert recommend_page.OTHER_RECIPE_LINE in said
        assert any(t.startswith('Use the recipe of a run of another person (') and t.endswith('q_v1)?') for t in said)
        h.click(h.dialog_button('Use recipe'))
        await wait_for(lambda: h.state.rec is not before, what='the recipe')
        assert h.state.rec.choices['lora_rank'].value == 32
        assert any(t.startswith('Using the recipe of a run of another person (') for t in h.labels('recommend'))
        assert any('The recommendation has the same value.' in t for t in h.labels('recommend'))
        h.click(h.button('Undo', 'recommend'))
        await wait_for(lambda: h.state.rec is before, what='undone')
    env(scenario)


def test_one_muted_line_without_hints(env):
    with_trainer(env, env.tmp)

    async def scenario(h):
        env.monkeypatch.setattr(bridge, 'history_runs', lambda inst: others(h, 'anna'))
        mark_all('anna')
        await recommend_ready(h)
        line = 'Mark runs of at least 2 other people as Good to see hints here.'
        await wait_for(lambda: line in h.labels('recommend'), what='the line')
        assert recommend_page.HINTS_TITLE not in h.labels('recommend')
        assert not h.els(ui.button, lambda e: e.text == 'Use this recipe', 'recommend')
    env(scenario)


def test_the_chosen_run_is_named_stays_chosen_and_is_not_named_in_the_yaml(env):
    with_trainer(env, env.tmp)
    env.monkeypatch.setattr(bridge, 'validate', lambda inst, path: (True, 'Valid.'))
    headers = []
    from rulz_optimizer import export
    real = export.write
    env.monkeypatch.setattr(export, 'write',
                            lambda cfg_, path, header='', **kw: headers.append(header) or real(cfg_, path, header, **kw))

    async def scenario(h):
        env.monkeypatch.setattr(bridge, 'history_runs', lambda inst: others(h, 'annaq', 'beaq'))
        mark_all('annaq', 'beaq')
        await recommend_ready(h)
        await wait_for(lambda: recommend_page.HINTS_TITLE in h.labels('recommend'), what='the hints')

        def picker():
            return h.els(ui.select, lambda e: e.props.get('label') == 'Good run of another person', 'recommend')[0]

        with h.state.tabs.client:
            picker().set_value(next(k for k, v in picker().options.items() if v == 'beaq_v1'))
        before = h.state.rec
        h.click(h.button('Use this recipe', 'recommend'))
        await wait_for(lambda: h.open_dialogs(), what='the dialog')
        assert 'Use the recipe of a run of another person (beaq_v1)?' in h.dialog_labels()
        h.click(h.dialog_button('Use recipe'))
        await wait_for(lambda: h.state.rec is not before, what='the recipe')
        assert 'Using the recipe of a run of another person (beaq_v1).' in h.labels('recommend')
        assert picker().options[picker().value] == 'beaq_v1'
        headers.clear()
        h.click(h.button('Save YAML', 'recommend'))
        await wait_for(lambda: headers, what='the file')
        assert 'Values from a run of another person: ' in headers[-1] and 'beaq' not in headers[-1]
    env(scenario)


def test_your_runs_leave_out_other_people_with_the_same_placeholder_trigger():
    runs = [run('mine', 80, trigger='ohwx', datasets=('anna_set',)), run('hers', 90, trigger='ohwx', datasets=('bea_set',)),
            run('bare', 70, trigger='ohwx', datasets=('images',))]
    pool = otherpeople.collect(hist(*runs), {}, 'krea2', 'ohwx', ['C:/d/anna_set'])
    assert pool.others == {'hers'}
    ev = yourruns.evidence(hist(*runs), {}, 'krea2', 'ohwx', pool.others)
    assert [r.id for r in ev.runs] == ['mine', 'bare'] and ev.best.id == 'mine' and ev.other_subject == 1
    # a trigger that names somebody joins their folders, and a page without a naming folder tells nobody apart
    named = [run('a', 80, trigger='elena', datasets=('beach_x',))]
    assert otherpeople.collect(hist(*named), {}, 'krea2', 'elena', ['C:/d/elena_photos']).others == set()
    assert otherpeople.collect(hist(*runs), {}, 'krea2', 'ohwx', ['C:/d/images']).others == set()


def test_without_a_scan_the_folders_field_says_who_is_on_the_page(env):
    with_trainer(env, env.tmp)

    async def scenario(h):
        folder = env.tmp / 'elena_photos'
        folder.mkdir()
        runs = [run('old', trigger='ohwx', datasets=('elena_photos',), config=cfg(), arch=h.state.model_id),
                person('bea', 'bea', config=cfg(), arch=h.state.model_id)]
        env.monkeypatch.setattr(bridge, 'history_runs', lambda inst: hist(*runs))
        mark_all('old', 'bea')
        h.field('Dataset folders', ui.textarea, 'recommend').set_value(str(folder))
        h.field('Trigger word', ui.input, 'recommend').set_value('elena')
        h.click(h.button('Recommend settings', 'recommend'))
        await wait_for(lambda: any('at least 2 other people' in t for t in h.labels('recommend')), what='the hints')
        assert not any('Good for 2 people' in t for t in h.labels('recommend'))
    env(scenario)
