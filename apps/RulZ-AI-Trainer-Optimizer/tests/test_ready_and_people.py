""""Ready to train?" (readiness.py) and saved people (people.py): the pure rules, the file, and the Recommend tab
switching between two people on one model. Made-up photos, no trainer, no GPU."""
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from nicegui import ui
from PIL import Image

from rulz_optimizer import bridge, caption_check, dataset_scan, people, races, readiness, recommend, settings
from rulz_optimizer.framing import FramingRule, FramingView
from rulz_optimizer.knowledge import load
from rulz_optimizer.ui import common, people_card, ready_card, recommend_page
from test_audit_2026_12_ui import ancestors, env, settle, wait_for, with_trainer  # noqa: F401 (env is a fixture)

APP = Path(__file__).resolve().parents[1]
MODEL = 'flux2_klein'


@pytest.fixture
def real():
    return load(APP / 'knowledge')


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv('RULZ_OPT_CONFIG_DIR', str(tmp_path / 'cfg'))
    settings.reset()
    yield tmp_path
    settings.reset()


def photos(base: Path, name: str, count=1, size=(32, 40)) -> Path:
    folder = base / name
    folder.mkdir(parents=True)
    for i in range(count):
        image = Image.new('RGB', size, 'red')
        image.paste('white', (0, 0, size[0] // 2, size[1]))  # contrast: equal photos count as duplicates
        image.save(folder / f'{name}{i}.png')
        (folder / f'{name}{i}.txt').write_text(f'{name}, standing in a park', encoding='utf-8')
    return folder


def assess(knowledge, scan=None, **kwargs):
    args = dict(knowledge=knowledge, model_id=MODEL, scan=scan, scan_state=readiness.DONE, trigger='anna', vram_gb=24,
                rec=None, rec_state=readiness.DONE, caption_state=readiness.DONE, caption_issues=[],
                caption_warning='', trainer_checks=[('anna', readiness.DONE, FramingView(has_report=True))])
    args.update(kwargs)
    return readiness.assess(**args)


# ---------------------------------------------------------------------------------------------------------------------
# readiness
# ---------------------------------------------------------------------------------------------------------------------

def test_trigger_words():
    assert readiness.cleaned_trigger('10_anna') == 'anna' and readiness.cleaned_trigger('5 anna') == 'anna'
    for unclear in ('m@d4', 'anna2', 'ann4_x', 'anna'):
        assert readiness.cleaned_trigger(unclear) == ''
    assert all(readiness.trigger_problem(t) for t in ('10_anna', 'm@d4', 'anna2'))
    assert not any(readiness.trigger_problem(t) for t in ('anna', "O'Brien", 'mary-jane', 'Zoë Smith'))


def test_nothing_found_never_hides_an_unfinished_check(real):
    report = assess(real)
    assert (report.level, report.line, report.complete) == (readiness.NONE, 'By these checks.', True)
    report = assess(real, caption_state=readiness.RUNNING, rec_state=readiness.OUT_OF_DATE, trainer_checks=[])
    assert report.level == readiness.NONE and not report.complete
    for words in ('Still running: caption check.', "Not run: trainer's dataset check.", 'Out of date: recommendation.'):
        assert words in report.line
    assert 'By these checks' not in report.line
    assert 'photo count and resolution limits' in assess(None).line


def test_levels_limits_and_file_names(real, tmp_path):
    scan = dataset_scan.scan([photos(tmp_path, 'anna', 8)])
    report = assess(real, scan, vram_gb=None, trigger='10_anna')
    assert report.level == readiness.FIX and report.items[0].vram
    texts = [i.text for i in report.items]
    assert any('14 or fewer' in t for t in texts) and any('Low resolution' in t for t in texts)
    named = next(i for i in report.items if i.fix)
    assert named.fix == 'anna' and 'knowledge base advises' in named.text
    small = next(i for i in report.items if i.short == 'small photos')
    assert small.files[0] == 'anna0.png' and len(small.files) == 8 and not small.covered


def test_what_the_recommendation_warns_about_is_not_said_again(real, tmp_path):
    scan = dataset_scan.scan([photos(tmp_path, 'anna', 20, (1024, 1024))])
    rec = recommend.recommend(real, MODEL, scan, recommend.Goals(trigger='anna'))
    report = assess(real, scan, vram_gb=None, rec=rec)
    assert report.level == readiness.FIX and report.elsewhere >= 1
    assert all(i.covered for i in report.items if i.vram)
    duplicates = next(i for i in report.items if i.short)
    assert duplicates.covered and duplicates.files


def test_trainer_check_states(real):
    view = FramingView(has_report=True, warnings=['x'])
    report = assess(real, trainer_checks=[('a', readiness.OUT_OF_DATE, view), ('b', readiness.RUNNING, None)])
    assert report.level == readiness.LOOK and 'Out of date' in report.line and 'Still running' in report.line
    assert "1 warning" in report.items[0].text


def test_knowledge_rules_are_not_called_trainer_warnings(real):
    distant = FramingRule('no_distant_shots', 'text', 'why')
    closeups = FramingRule('few_closeups', 'text', 'why')
    report = assess(real, trainer_checks=[('a', readiness.DONE, FramingView(has_report=True, rules=[distant]))])
    assert [i.text for i in report.items] == ['The knowledge base has 1 framing note (listed below).']
    said = 'Only 1 of 12 photos is a close face shot; headshot probes will drift'
    view = FramingView(has_report=True, warnings=[said], rules=[closeups])
    report = assess(real, trainer_checks=[('a', readiness.DONE, view)])
    assert [i.text for i in report.items] == ["The trainer's dataset check has 1 warning (listed below)."]


# ---------------------------------------------------------------------------------------------------------------------
# people.json
# ---------------------------------------------------------------------------------------------------------------------

def who(folders, trigger='anna', **extra):
    out = {'folders': folders, 'trigger': trigger, 'model': MODEL, 'variant': '', 'goal': 'likeness', 'focus': 'face',
           'target': 'vast', 'vram_gb': 24.0, 'base_config': ''}
    out.update(extra)
    return out


def test_same_person_is_updated_and_keeps_the_name(home):
    first = people.remember(who(['/d/a', '/d/b']))
    people.rename(first, 'Anna B')
    assert people.remember(who(['/d/b', '/d/a'], vram_gb=12)) == first
    data = people.read()[0]
    assert len(data) == 1 and data[first]['name'] == 'Anna B' and data[first]['vram_gb'] == 12
    other = people.remember(who(['/d/a', '/d/b'], trigger='bea'))
    assert other != first and len(people.read()[0]) == 2
    assert people.read()[0][other]['name'] == 'bea'
    key = people.remember(who(['/d/photos'], trigger=''))
    assert people.read()[0][key]['name'] == 'photos'
    people.delete(first)
    assert first not in people.read()[0]


def test_odd_and_damaged_people_file(home):
    path = people.people_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({'ok': {'folders': ['/d/a', 5, ''], 'model': MODEL, 'vram_gb': 'lots', 'goal': 7},
                                'no-folders': {'model': MODEL}, 'text': 'x'}), encoding='utf-8')
    data, problem = people.read()
    assert list(data) == ['ok'] and not problem
    assert data['ok']['folders'] == ['/d/a'] and data['ok']['vram_gb'] is None and data['ok']['goal'] == 'balanced'
    path.write_text('{broken', encoding='utf-8')
    assert people.read() == ({}, people.DAMAGED)
    assert path.read_text(encoding='utf-8') == '{broken'
    people.remember(who(['/d/a']))
    assert len(list(path.parent.glob('people.unreadable-*.json'))) == 1 and len(people.read()[0]) == 1


# ---------------------------------------------------------------------------------------------------------------------
# the page
# ---------------------------------------------------------------------------------------------------------------------

def select(h):
    return h.field('Person', ui.select, 'recommend')


def trigger_box(h):
    return h.field('Trigger word', ui.input, 'recommend')


def folders_box(h):
    return h.field('Dataset folders', ui.textarea, 'recommend')


def press(h, text):
    """The one button of this text on view (the new look hides the old Recommend button and shows its own)."""
    (button,) = h.els(ui.button, lambda e: e.text == text and not any('rz-old-only' in a.classes for a in ancestors(e))
                      if h.state.new else e.text == text and not any('rz-new-only' in a.classes for a in ancestors(e)),
                      'recommend')
    h.click(button)


async def train(h, folder, trigger, vram=24):
    """Scan and recommend for one person, as the user does it; the person is saved."""
    before = len(people.read()[0])
    h.field('Model', ui.select, 'recommend').set_value(MODEL)
    folders_box(h).set_value(str(folder))
    trigger_box(h).set_value(trigger)
    h.field('GPU memory (GB)', ui.number, 'recommend').set_value(vram)
    h.click(h.button('Scan folders', 'recommend'))
    await wait_for(lambda: h.state.folders == [folder], what='the scan')
    press(h, 'Recommend settings')
    await wait_for(lambda: h.state.rec is not None, what='the recommendation')
    await wait_for(lambda: len(people.read()[0]) == before + 1 and select(h).value is not None, what='the saved person')
    return select(h).value


def page_text(h):
    fields = [str(folders_box(h).value), str(trigger_box(h).value)]
    fields += [str(h.field('Job name', ui.input, 'recommend').value or '')]
    return ' '.join(h.labels('recommend') + fields)


@pytest.mark.parametrize('look', ['old', 'new'])
def test_switching_two_people_on_one_model(env, look):
    settings.get().ui = look
    a, b = photos(env.tmp, 'anna', 2), photos(env.tmp, 'bea', 3)

    async def scenario(h):
        anna = await train(h, a, 'anna')
        h.field('Job name', ui.input, 'recommend').set_value('annas_job')
        bea = await train(h, b, 'bea', vram=12)
        assert anna != bea
        for key, folder, name, other, vram in ((anna, a, 'anna', 'bea', 24), (bea, b, 'bea', 'anna', 12),
                                               (anna, a, 'anna', 'bea', 24)):
            select(h).set_value(None)
            select(h).set_value(key)
            await wait_for(lambda: h.state.folders == [folder], what=f'the scan of {name}')
            await settle()
            assert h.state.rec is None and h.state.goals is None
            assert select(h).value == key and trigger_box(h).value == name
            assert h.field('GPU memory (GB)', ui.number, 'recommend').value == vram
            assert h.field('Job name', ui.input, 'recommend').value == ''
            text = page_text(h)
            assert f'{other}0.png' not in text and other not in trigger_box(h).value and 'annas_job' not in text
            assert 'Ready to train?' in h.labels('recommend')
    env(scenario)


def test_a_slow_scan_of_the_previous_person_is_thrown_away(env):
    a, b = photos(env.tmp, 'anna', 2), photos(env.tmp, 'bea', 3)
    real_scan, hold, started = dataset_scan.scan, threading.Event(), threading.Event()

    async def scenario(h):
        anna = await train(h, a, 'anna')
        bea = await train(h, b, 'bea')

        def slow(folders, **kwargs):
            if folders == [a]:
                started.set()
                hold.wait(10)
            return real_scan(folders, **kwargs)

        env.monkeypatch.setattr(dataset_scan, 'scan', slow)
        select(h).set_value(anna)
        await wait_for(started.is_set, what='the slow scan')
        assert 'Still running: folder scan' in ' '.join(h.labels('recommend'))
        select(h).set_value(bea)
        await wait_for(lambda: h.state.folders == [b], what='the scan of bea')
        hold.set()
        await settle(0.5)
        assert h.state.folders == [b] and h.state.scan.image_count == 3 and trigger_box(h).value == 'bea'
        assert h.button('Scan folders', 'recommend').enabled and h.button('Recommend settings', 'recommend').enabled
    env(scenario)


def test_a_missing_folder_is_said_and_nothing_is_scanned(env):
    people.remember(who([str(env.tmp / 'gone')]))

    async def scenario(h):
        await wait_for(lambda: bool(h.els(ui.select, lambda e: e.props.get('label') == 'Person' and e.options)),
                       what='the list')
        (key,) = select(h).options
        select(h).set_value(key)
        await wait_for(lambda: any('no longer exists' in t for t in h.labels('recommend')), what='the line')
        assert h.state.scan is None and h.state.rec is None
    env(scenario)


def test_rename_and_delete(env):
    a = photos(env.tmp, 'anna', 1)

    async def scenario(h):
        key = await train(h, a, 'anna')
        h.click(h.button('Rename', 'recommend'))
        await wait_for(lambda: h.open_dialogs(), what='the dialog')
        (name,) = [e for d in h.open_dialogs() for e in d.descendants() if isinstance(e, ui.input)]
        name.set_value('Anna B')
        h.click(h.dialog_button('Save name'))
        await wait_for(lambda: select(h).options.get(key) == 'Anna B', what='the new name')
        h.click(h.button('Delete', 'recommend'))
        await wait_for(lambda: h.open_dialogs(), what='the question')
        assert people_card.DELETE_DETAIL in h.dialog_labels()
        h.click(h.dialog_button('Delete entry'))
        await wait_for(lambda: not people.read()[0], what='the delete')
        assert (a / 'anna0.png').exists()
    env(scenario)


def test_second_seed_of_another_person_is_not_shown(env):
    a, b = photos(env.tmp, 'anna', 1), photos(env.tmp, 'bea', 1)
    entry = SimpleNamespace(data={'race_job': 'anna_race', 'queue': 'local', 'config2': 'x', 'config2_sha': '',
                                  'folders': [str(a)], 'seeds': {'1234': {}}})
    env.monkeypatch.setattr(races, 'pending_seconds', lambda: {'k': (entry.data, 42, 1234, {})})
    people.remember(who([str(a)]))
    people.remember(who([str(b)], trigger='bea'))

    async def scenario(h):
        await wait_for(lambda: any('anna_race' in t for t in h.labels('recommend')), what='the waiting seed')
        await wait_for(lambda: len(select(h).options) == 2, what='the list')
        data = people.read()[0]
        ids = {e['trigger']: k for k, e in data.items()}
        select(h).set_value(ids['bea'])
        await wait_for(lambda: h.state.folders == [b], what='the scan')
        await settle()
        assert not any('anna_race' in t for t in h.labels('recommend'))
        assert recommend_page.HIDDEN_SEEDS_LINE.format(n=1) in h.labels('recommend')
        select(h).set_value(ids['anna'])
        await wait_for(lambda: any('anna_race' in t for t in h.labels('recommend')), what='the seed again')
    env(scenario)


@pytest.mark.parametrize('look', ['old', 'new'])
def test_summary_follows_the_inputs_and_offers_the_cleaned_word(env, look):
    settings.get().ui = look
    folder = photos(env.tmp, '10_anna', 2)
    with_trainer(env, env.tmp)
    env.monkeypatch.setattr(bridge, 'dataset_check_report', lambda inst, f: {'ok': True, 'report': None})

    async def scenario(h):
        folders_box(h).set_value(str(folder))
        h.click(h.button('Scan folders', 'recommend'))
        await wait_for(lambda: h.state.scan is not None, what='the scan')
        await wait_for(lambda: any("Not run: trainer's dataset check, recommendation." == t
                                   for t in h.labels('recommend')), what='the line')
        assert readiness.FIX in h.labels('recommend')  # GPU memory is empty
        h.click(h.button('Use "anna" as the trigger', 'recommend'))
        assert trigger_box(h).value == 'anna'
        assert not h.els(ui.button, lambda e: e.text == 'Use "anna" as the trigger', 'recommend')
        h.field('GPU memory (GB)', ui.number, 'recommend').set_value(24)
        await wait_for(lambda: readiness.FIX not in h.labels('recommend'), what='the new level')
        press(h, 'Recommend settings')
        await wait_for(lambda: h.state.rec is not None, what='the recommendation')
        await settle()
        assert not any('Out of date' in t for t in h.labels('recommend'))
        h.field('GPU memory (GB)', ui.number, 'recommend').set_value(12)
        await wait_for(lambda: any('Out of date: recommendation.' in t for t in h.labels('recommend')), what='stale')
        folders_box(h).set_value(str(folder) + '\n/else')
        await wait_for(lambda: any('Out of date: folder scan, recommendation.' in t for t in h.labels('recommend')),
                       what='the stale scan')
    env(scenario)


def shown(h):
    """Every label of the tab, also those in folded lists."""
    return [e.text for e in h.els(ui.label, None, 'recommend')]


def short_captions(folder):
    for text in folder.glob('*.txt'):
        text.write_text('x', encoding='utf-8')
    return folder


async def listed(h, count):
    await wait_for(lambda: len(h.els(ui.select, lambda e: e.props.get('label') == 'Person' and len(e.options) == count,
                                     'recommend')) == 1, what='the list')
    return {e['folders'][0]: key for key, e in people.read()[0].items()}


@pytest.mark.parametrize('look', ['old', 'new'])
def test_captions_and_dataset_check_go_with_the_person(env, look):
    settings.get().ui = look
    a, gone = short_captions(photos(env.tmp, 'anna', 2)), env.tmp / 'gone'
    with_trainer(env, env.tmp)
    env.monkeypatch.setattr(bridge, 'dataset_check_report',
                            lambda inst, f: {'ok': True, 'report': {'count': 2, 'warnings': ['ANNA trainer warning']}})
    people.remember(who([str(a)], trigger='ohwx'))
    people.remember(who([str(gone)], trigger='ohwx'))

    async def scenario(h):
        ids = await listed(h, 2)
        select(h).set_value(ids[str(a)])
        await wait_for(lambda: 'anna0.png' in shown(h) and 'ANNA trainer warning' in shown(h), what='the checks')
        select(h).set_value(ids[str(gone)])
        await wait_for(lambda: any('no longer exists' in t for t in shown(h)), what='the line')
        await settle(0.5)
        assert not any('anna0' in t or 'ANNA' in t or 'too short' in t for t in shown(h))
        assert not h.els(ui.button, lambda e: e.text == "Run the trainer's dataset check", 'recommend')
    env(scenario)


def test_a_late_caption_check_of_the_previous_person_is_dropped(env):
    a, gone = short_captions(photos(env.tmp, 'anna', 2)), env.tmp / 'gone'
    people.remember(who([str(a)], trigger='ohwx'))
    people.remember(who([str(gone)], trigger='ohwx'))
    real_check, hold, started = caption_check.check_captions, threading.Event(), threading.Event()

    def slow(scan, trigger):
        started.set()
        hold.wait(10)
        return real_check(scan, trigger)

    env.monkeypatch.setattr(caption_check, 'check_captions', slow)

    async def scenario(h):
        ids = await listed(h, 2)
        select(h).set_value(ids[str(a)])
        await wait_for(started.is_set, what='the slow check')
        select(h).set_value(ids[str(gone)])
        await wait_for(lambda: any('no longer exists' in t for t in shown(h)), what='the line')
        hold.set()
        await settle(0.5)
        assert not any('anna0' in t or 'too short' in t for t in shown(h))
    env(scenario)


@pytest.mark.parametrize('saved', ['', 'gone-variant'])
def test_the_variant_of_the_previous_person_does_not_stay(env, saved):
    a, b = photos(env.tmp, 'anna', 1), photos(env.tmp, 'bea', 1)
    people.remember(who([str(a)], model='zimage', variant=saved))
    people.remember(who([str(b)], trigger='bea', model='zimage', variant='turbo'))

    async def scenario(h):
        ids = await listed(h, 2)
        variant = h.field('Variant', ui.select, 'recommend')
        select(h).set_value(ids[str(b)])
        await wait_for(lambda: h.state.folders == [b], what='bea')
        assert variant.value == 'turbo'
        select(h).set_value(ids[str(a)])
        await wait_for(lambda: h.state.folders == [a], what='anna')
        assert variant.value is None
    env(scenario)


def test_a_trigger_with_combining_marks_is_a_word():
    # accents typed as two characters (NFD), and Devanagari vowel signs and virama
    for word in ('Zoe\u0308', 'Jose\u0301 Luis', '\u092a\u094d\u0930\u093f\u092f\u093e', 'q\u0303a'):
        assert not readiness.trigger_problem(word), word
    for word in ('\u0301anna', 'anna \u0301', 'anna2\u0301'):  # a mark with no letter before it
        assert readiness.trigger_problem(word), word


def test_a_person_saved_without_a_trigger_is_filled_in_not_doubled(home):
    first = people.remember(who(['/d/photos'], trigger=''))
    assert people.remember(who(['/d/photos'], trigger='photos')) == first
    data = people.read()[0]
    assert len(data) == 1 and data[first]['trigger'] == 'photos' and data[first]['name'] == 'photos'
    assert people.remember(who(['/d/photos'], trigger='bea')) != first and len(people.read()[0]) == 2
    renamed = people.remember(who(['/d/x'], trigger=''))
    people.rename(renamed, 'Anna B')
    assert people.remember(who(['/d/x'])) == renamed and people.read()[0][renamed]['name'] == 'Anna B'
    unnamed = people.remember(who(['/d/y'], trigger=''))
    assert people.remember(who(['/d/y'])) == unnamed and people.read()[0][unnamed]['name'] == 'anna'


def test_picking_a_person_without_a_trigger_and_recommending_keeps_one_entry(env):
    a = photos(env.tmp, 'anna', 2)
    people.remember(who([str(a)], trigger=''))

    async def scenario(h):
        ids = await listed(h, 1)
        select(h).set_value(ids[str(a)])
        await wait_for(lambda: h.state.folders == [a], what='the scan')
        assert trigger_box(h).value == 'anna'  # the scan fills it from the folder
        press(h, 'Recommend settings')
        await wait_for(lambda: any(e['trigger'] == 'anna' for e in people.read()[0].values()), what='the save')
        await settle()
        assert list(people.read()[0]) == [ids[str(a)]] and select(h).value == ids[str(a)]
    env(scenario)
