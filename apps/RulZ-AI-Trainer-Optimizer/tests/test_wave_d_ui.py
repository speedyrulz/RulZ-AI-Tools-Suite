"""Wave D in the UI: "Race these" and the dataset check on the Recommend tab, the race verdict and the AI's look at the
samples on the Runs tab.

Driven through NiceGUI's user simulation as in test_wave_c_ui.py (no browser, no trainer, no GPU, no AI program). The
trainer's dataset check, the AI helper and the queue calls are faked by monkeypatching the bridge and flawspot.
"""
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml
from nicegui import ui
from PIL import Image

from rulz_optimizer import advisor, bridge, export, flawspot, race, trainer_keys
from rulz_optimizer.ui import recommend_page, runs_page
from test_audit_2026_12_ui import (env, find_runs, make_run, recommend_ready, settle,  # noqa: F401 (env is a fixture)
                                   wait_for, with_trainer)

MODEL = 'flux2_klein'  # its learning_rate is disputed and lists two race sides


async def pick_model(h, model=MODEL):
    h.field('Model', ui.select, 'recommend').set_value(model)


async def recommend_klein(h):
    await pick_model(h)
    return await recommend_ready(h)


def _row_key(button):
    """The setting a 'Race these' button belongs to: the first cell of its table row."""
    row = button.parent_slot.parent.parent_slot.parent  # button -> td.why -> tr
    first = next(e for e in row.descendants() if isinstance(e, ui.label))
    return first.text


def race_buttons(h, key='learning_rate'):
    """The learning rate's 'Race these' button(s): flux2_klein also races network_type (LoRA or LoKr 4)."""
    return h.els(ui.button, lambda e: e.text == 'Race these' and _row_key(e) == key, 'recommend')


async def open_race(h):
    (btn,) = race_buttons(h)
    h.click(btn)
    await wait_for(lambda: h.open_dialogs(), what='the race dialog')
    await wait_for(lambda: any('rows x' in t for t in h.dialog_labels()), what='the race plan')


def dialog_boxes(h):
    return {e.text: e for d in h.open_dialogs() for e in d.descendants() if isinstance(e, ui.checkbox)}


def export_file(h, name):
    return h.tmp / 'export' / f'{name}.yaml'


JOB = 'myphotos_flux2_klein_race_learning_rate'
LOOKING = runs_page.LOOKING_LINE


# ---------------------------------------------------------------------------------------------------------------------
# Race these
# ---------------------------------------------------------------------------------------------------------------------

def test_race_button_only_on_a_disputed_setting_with_sides(env):
    async def scenario(h):
        await recommend_klein(h)
        assert len(race_buttons(h)) == 1
        keys = [e.text for e in h.els(ui.label, lambda e: e.text == 'learning_rate', 'recommend')]
        assert keys == ['learning_rate']
        # a model whose disputed settings list no sides gets no button
        h.field('Model', ui.select, 'recommend').set_value('krea2')
        await settle(0.2)
        assert race_buttons(h) == []
    env(scenario)


def test_race_dialog_shows_the_rows_the_cost_and_the_twin_line(env):
    async def scenario(h):
        await recommend_klein(h)
        await open_race(h)
        labels = h.dialog_labels()
        assert 'Race these: learning_rate' in labels
        assert any(t.startswith('The recommendation uses learning_rate = 5e-05') for t in labels)
        assert recommend_page.RACE_TWIN_LINE in labels
        assert any(t.startswith('Rows: current, lr2e-5, lr1e-4, twin.') for t in labels)
        assert '4 rows x 1000 steps = 4000 training steps.' in labels
        assert recommend_page.RACE_COST_LINE in labels
        assert recommend_page.RACE_NOT_COUNTED_LINE in labels
        assert recommend_page.RACE_WEAK_LINE in labels
        assert any(t.startswith('This PC: ') for t in labels) and any(t.startswith('vast.ai: ') for t in labels)
        assert 'Changes: learning_rate = 2e-05' in labels and 'Changes: learning_rate = 0.0001' in labels
        boxes = dialog_boxes(h)
        assert boxes['lr2e-5'].value and boxes['lr1e-4'].value
        assert boxes['Add a twin row (the noise ruler)'].value
        assert boxes[recommend_page.RACE_SECOND_LINE].value is False
        assert h.dialog_button('Save race config').enabled
    env(scenario)


def test_race_rows_follow_the_checkboxes_and_nothing_to_race_shows_the_reason(env):
    async def scenario(h):
        await recommend_klein(h)
        await open_race(h)
        boxes = dialog_boxes(h)
        boxes['Add a twin row (the noise ruler)'].set_value(False)
        await wait_for(lambda: any(t.startswith('Rows: current, lr2e-5, lr1e-4.') for t in h.dialog_labels()),
                       what='no twin row')
        assert '3 rows x 1000 steps = 3000 training steps.' in h.dialog_labels()
        boxes['lr2e-5'].set_value(False)
        await wait_for(lambda: any(t.startswith('Rows: current, lr1e-4.') for t in h.dialog_labels()), what='one side')
        boxes['lr1e-4'].set_value(False)
        await wait_for(lambda: any('nothing to race' in t for t in h.dialog_labels()), what='the reason')
        assert not h.dialog_button('Save race config').enabled
        assert not any(t.startswith('Rows:') for t in h.dialog_labels())
    env(scenario)


def test_race_save_writes_the_race_config_and_the_second_seed_copy(env):
    async def scenario(h):
        await recommend_klein(h)
        await open_race(h)
        dialog_boxes(h)[recommend_page.RACE_SECOND_LINE].set_value(True)
        h.click(h.dialog_button('Save race config'))
        await wait_for(lambda: export_file(h, JOB + '_s2').exists(), what='the second-seed copy')
        first = export.load_trainer_config(export_file(h, JOB))
        second = export.load_trainer_config(export_file(h, JOB + '_s2'))
        assert first['job_name'] == JOB and second['job_name'] == JOB + '_s2'
        assert first['race'] is True and first['race_drop_lowest'] is False
        assert [r['name'] for r in first['race_configs']] == ['current', 'lr2e-5', 'lr1e-4', 'twin']
        assert first['steps'] == 1000
        used = first.get('seed', trainer_keys.DEFAULTS['seed'])  # the recommender leaves the seed at the default
        assert second['seed'] == race.second_seed(used) != used
        assert second['race_configs'] == first['race_configs']
        text = export_file(h, JOB).read_text(encoding='utf-8')
        assert 'Race of learning_rate: current, lr2e-5, lr1e-4, twin' in text
        await wait_for(lambda: any(t.startswith('Saved ') for t in h.labels('recommend')), what='the status')
        assert 'Second-seed copy: Saved ' in ' '.join(h.labels('recommend'))
    env(scenario)


def test_race_save_asks_before_replacing_a_file_it_did_not_write(env):
    async def scenario(h):
        await recommend_klein(h)
        target = export_file(h, JOB)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text('mine: true\n', encoding='utf-8')
        await open_race(h)
        h.click(h.dialog_button('Save race config'))
        await wait_for(lambda: any(t.startswith('Replace ') for t in h.dialog_labels()), what='the replace question')
        h.click(h.dialog_button('Cancel'))
        await wait_for(lambda: 'Not saved: the existing file was kept.' in h.labels('recommend'), what='kept')
        assert target.read_text(encoding='utf-8') == 'mine: true\n'
    env(scenario)


def test_race_queue_and_validate_use_the_pages_trainer_paths(env):
    with_trainer(env, env.tmp)
    calls = []
    env.monkeypatch.setattr(bridge, 'queue_local', lambda inst, path, who: calls.append(('local', Path(path))) or (True, 'Queued.'))
    env.monkeypatch.setattr(bridge, 'validate', lambda inst, path: calls.append(('validate', Path(path))) or (True, 'Valid.'))

    async def scenario(h):
        await recommend_klein(h)
        await open_race(h)
        h.click(h.dialog_button('Queue locally'))
        await wait_for(lambda: calls, what='the queue call')
        assert calls == [('local', export_file(h, JOB))]
        await wait_for(lambda: 'Queued.' in ' '.join(h.labels('recommend')), what='the status')
        await open_race(h)
        h.click(h.dialog_button('Validate'))
        await wait_for(lambda: len(calls) == 2, what='the validate call')
        assert calls[1] == ('validate', export_file(h, JOB))
    env(scenario)


def test_race_is_disabled_with_the_reason_when_there_are_no_probes(env):
    async def scenario(h):
        await pick_model(h)
        h.click(h.button('Recommend settings', 'recommend'))  # no dataset scanned: no folders, so no probes
        await wait_for(lambda: h.state.rec is not None, what='the recommendation')
        await settle(0.2)
        (btn,) = race_buttons(h)
        assert not btn.enabled
        assert 'A race needs likeness probes: set probe_every above 0.' in h.labels('recommend')
    env(scenario)


def test_race_dialog_changed_recommendation_saves_nothing(env):
    async def scenario(h):
        await recommend_klein(h)
        await open_race(h)
        h.state.rec = None  # the recommendation went while the dialog was open
        h.click(h.dialog_button('Save race config'))
        await wait_for(lambda: any('changed meanwhile' in n for n in h.notices()), what='the notice')
        assert not export_file(h, JOB).exists()
    env(scenario)


# ---------------------------------------------------------------------------------------------------------------------
# Dataset check
# ---------------------------------------------------------------------------------------------------------------------

REPORT = {'count': 20, 'created': '2026-12-01 10:00', 'stale': False,
          'framing': {'headshot': 1, 'upper': 15, 'full': 4, 'unknown': 0},
          'faces': {'available': True, 'size_share': {'bins': [0.0, 0.10, 0.17, 0.24, 0.34, 0.50, 1.0],
                                                      'counts': [0, 0, 2, 6, 6, 4]}},
          'warnings': ['Only 1 of 20 photos is a close face shot.'], 'unavailable': []}


def check_labels(h):
    return h.labels('recommend')


async def scan_only(h):
    ds = h.tmp / 'myphotos'
    ds.mkdir()
    Image.new('RGB', (32, 40), 'red').save(ds / 'one.png')
    (ds / 'one.txt').write_text('myphotos, portrait', encoding='utf-8')
    h.field('Dataset folders', ui.textarea, 'recommend').set_value(str(ds))
    h.click(h.button('Scan folders', 'recommend'))
    await wait_for(lambda: h.state.scan is not None, what='the scan')
    return ds


def test_dataset_check_shows_the_saved_report(env):
    with_trainer(env, env.tmp)
    seen = []
    env.monkeypatch.setattr(bridge, 'dataset_check_report',
                            lambda inst, folder: seen.append(Path(folder)) or {'ok': True, 'report': dict(REPORT)})

    async def scenario(h):
        ds = await scan_only(h)
        await wait_for(lambda: '20 photos checked on 2026-12-01 10:00.' in check_labels(h), what='the report')
        assert seen == [ds]
        labels = check_labels(h)
        assert '1 (5%)' in labels and '15 (75%)' in labels and '4 (20%)' in labels and '0 (0%)' in labels
        assert 'Headshots' in labels and 'Waist-up' in labels and 'Full body' in labels and 'Unknown' in labels
        assert 'Only 1 of 20 photos is a close face shot.' in labels  # the trainer's sentence, verbatim
        assert any('close face shots' in t for t in labels)  # the knowledge rule that applies and its numbers
        assert recommend_page.CHECK_STALE_LINE not in labels
        assert any(e.text == "Run the trainer's dataset check" for e in h.els(ui.button, None, 'recommend'))
    env(scenario)


def test_dataset_check_stale_none_and_old_trainer(env):
    with_trainer(env, env.tmp)
    answers = [{'ok': True, 'report': dict(REPORT, stale=True)}, {'ok': True, 'report': None},
               {'ok': False, 'message': 'The dataset check needs RulZ AI Trainer 4.18.0 or newer.'}]
    env.monkeypatch.setattr(bridge, 'dataset_check_report', lambda inst, folder: answers[0])

    async def scenario(h):
        await scan_only(h)
        await wait_for(lambda: recommend_page.CHECK_STALE_LINE in check_labels(h), what='the stale line')
        answers[0] = answers[1]
        h.click(h.button('Scan folders', 'recommend'))
        await wait_for(lambda: recommend_page.NO_CHECK_LINE in check_labels(h), what='no check yet')
        assert any(e.text == "Run the trainer's dataset check" for e in h.els(ui.button, None, 'recommend'))
        answers[0] = answers[2]
        h.click(h.button('Scan folders', 'recommend'))
        await wait_for(lambda: 'The dataset check needs RulZ AI Trainer 4.18.0 or newer.' in check_labels(h),
                       what='the old trainer message')
        assert not any(e.text == "Run the trainer's dataset check" for e in h.els(ui.button, None, 'recommend'))
    env(scenario)


def test_dataset_check_without_a_trainer_says_so(env):
    async def scenario(h):
        await scan_only(h)
        await wait_for(lambda: recommend_page.CHECK_NO_TRAINER_LINE in check_labels(h), what='the line')
    env(scenario)


class FakeRun:
    """bridge.dataset_check_run stand-in: records its arguments, reports progress, and waits for the gate or a cancel."""

    def __init__(self, result=None):
        self.calls, self.gate, self.saw_cancel = [], threading.Event(), False
        self.result = result or {'ok': True, 'report': dict(REPORT, count=40)}
        self.started = threading.Event()

    def __call__(self, inst, folder, resolutions=None, progress=None, cancel=None, timeout=3600):
        self.calls.append((Path(folder), resolutions))
        progress(0.5, 'Looking at photo 20 of 40')
        self.started.set()
        for _ in range(400):
            if cancel():
                self.saw_cancel = True
                return {'ok': False, 'cancelled': True, 'message': 'The dataset check was cancelled.'}
            if self.gate.wait(0.02):
                return self.result
        return {'ok': False, 'message': 'never released'}


def test_dataset_check_run_confirms_shows_progress_and_replaces_the_report(env):
    with_trainer(env, env.tmp)
    env.monkeypatch.setattr(bridge, 'dataset_check_report', lambda inst, folder: {'ok': True, 'report': None})
    fake = FakeRun()
    env.monkeypatch.setattr(bridge, 'dataset_check_run', fake)

    async def scenario(h):
        await recommend_klein(h)  # a recommendation exists: its resolutions go to the check
        await wait_for(lambda: recommend_page.NO_CHECK_LINE in check_labels(h), what='no check yet')
        h.click(h.button("Run the trainer's dataset check", 'recommend'))
        await wait_for(lambda: h.open_dialogs(), what='the confirm')
        text = ' '.join(h.dialog_labels())
        assert 'CPU (no GPU)' in text and 'many minutes' in text and '.rulz_cache' in text and 'download' in text
        h.click(h.dialog_button('Cancel'))
        await settle(0.1)
        assert fake.calls == []
        h.click(h.button("Run the trainer's dataset check", 'recommend'))
        await wait_for(lambda: h.open_dialogs(), what='the confirm')
        h.click(h.dialog_button('Run the check'))
        await wait_for(lambda: fake.started.is_set(), what='the run')
        await wait_for(lambda: 'Looking at photo 20 of 40' in check_labels(h), what='the progress text')
        bars = h.els(ui.linear_progress, None, 'recommend')
        assert len(bars) == 1
        assert fake.calls[0][1] == h.state.rec.config()['resolutions']
        assert not any(e.text == "Run the trainer's dataset check" and e.enabled
                       for e in h.els(ui.button, None, 'recommend'))
        fake.gate.set()
        await wait_for(lambda: '40 photos checked on 2026-12-01 10:00.' in check_labels(h), what='the new report')
        assert not h.els(ui.linear_progress, None, 'recommend')
    env(scenario)


def test_dataset_check_cancel_keeps_the_old_report(env):
    with_trainer(env, env.tmp)
    env.monkeypatch.setattr(bridge, 'dataset_check_report', lambda inst, folder: {'ok': True, 'report': dict(REPORT)})
    fake = FakeRun()
    env.monkeypatch.setattr(bridge, 'dataset_check_run', fake)

    async def scenario(h):
        await scan_only(h)
        await wait_for(lambda: '20 photos checked on 2026-12-01 10:00.' in check_labels(h), what='the report')
        h.click(h.button("Run the trainer's dataset check", 'recommend'))
        await wait_for(lambda: h.open_dialogs(), what='the confirm')
        h.click(h.dialog_button('Run the check'))
        await wait_for(lambda: fake.started.is_set(), what='the run')
        await wait_for(lambda: any(e.text == 'Cancel' for e in h.els(ui.button, None, 'recommend')), what='Cancel')
        h.click(h.button('Cancel', 'recommend'))
        await wait_for(lambda: 'Cancelled: nothing was changed.' in check_labels(h), what='the cancel note')
        assert fake.saw_cancel
        assert '20 photos checked on 2026-12-01 10:00.' in check_labels(h)
    env(scenario)


def test_dataset_check_failure_is_shown_and_keeps_the_report(env):
    with_trainer(env, env.tmp)
    env.monkeypatch.setattr(bridge, 'dataset_check_report', lambda inst, folder: {'ok': True, 'report': None})
    fake = FakeRun({'ok': False, 'message': 'The face detector could not be loaded.'})
    env.monkeypatch.setattr(bridge, 'dataset_check_run', fake)

    async def scenario(h):
        await scan_only(h)
        await wait_for(lambda: recommend_page.NO_CHECK_LINE in check_labels(h), what='no check yet')
        h.click(h.button("Run the trainer's dataset check", 'recommend'))
        await wait_for(lambda: h.open_dialogs(), what='the confirm')
        h.click(h.dialog_button('Run the check'))
        await wait_for(lambda: fake.started.is_set(), what='the run')
        fake.gate.set()
        await wait_for(lambda: 'The face detector could not be loaded.' in check_labels(h), what='the message')
        assert recommend_page.NO_CHECK_LINE in check_labels(h)
    env(scenario)


def test_dataset_check_stops_when_the_dataset_is_scanned_again(env):
    with_trainer(env, env.tmp)
    env.monkeypatch.setattr(bridge, 'dataset_check_report', lambda inst, folder: {'ok': True, 'report': None})
    fake = FakeRun()
    env.monkeypatch.setattr(bridge, 'dataset_check_run', fake)

    async def scenario(h):
        await scan_only(h)
        await wait_for(lambda: recommend_page.NO_CHECK_LINE in check_labels(h), what='no check yet')
        h.click(h.button("Run the trainer's dataset check", 'recommend'))
        await wait_for(lambda: h.open_dialogs(), what='the confirm')
        h.click(h.dialog_button('Run the check'))
        await wait_for(lambda: fake.started.is_set(), what='the run')
        h.click(h.button('Scan folders', 'recommend'))
        await wait_for(lambda: fake.saw_cancel, what='the old check being cancelled')
        await wait_for(lambda: recommend_page.NO_CHECK_LINE in check_labels(h), what='the new drawing')
        assert not any(t.startswith('Cancelled') for t in check_labels(h)), 'the old check draws nothing'
        assert not h.els(ui.linear_progress, None, 'recommend')
    env(scenario)


# ---------------------------------------------------------------------------------------------------------------------
# Runs tab: the race verdict
# ---------------------------------------------------------------------------------------------------------------------

def make_race_run(base: Path, name='raceA') -> Path:
    path = base / name
    path.mkdir(parents=True)
    rows = [{'name': 'current'}, {'name': 'lr2e-5', 'learning_rate': 2e-05}, {'name': 'lr1e-4', 'learning_rate': 0.0001},
            {'name': 'twin'}]
    cfg = {'job_name': name, 'model_arch': 'flux2_klein', 'steps': 1000, 'seed': 42, 'race': True,
           'race_configs': rows}
    (path / 'config.yaml').write_text(yaml.safe_dump(cfg), encoding='utf-8')
    scores = {'current': (50, 52), 'lr2e-5': (70, 72), 'lr1e-4': (40, 41), 'twin': (51, 53)}
    lines = []
    for racer, (a, b) in scores.items():
        for step, value in ((600, a), (800, b)):
            lines.append('{"step": %d, "racer": "%s", "combined_norm_ema": %s, "face_norm": %s, "body_norm": %s}'
                         % (step, racer, value, value, value))
    (path / 'likeness.jsonl').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    (path / 'status.json').write_text('{"done": true}', encoding='utf-8')
    return path


async def open_path(h, base, path):
    select = await find_runs(h, base)
    select.set_value(str(path))
    await wait_for(lambda: 'What the numbers show' in h.labels('runs'), what='the run page')


def test_race_verdict_card_on_a_race_run(env):
    async def scenario(h):
        base = h.tmp / 'runs'
        await open_path(h, base if base.exists() else _mk(base), make_race_run(base))
        labels = h.labels('runs')
        assert 'Race verdict' in labels
        assert 'reference' in labels and 'ahead' in labels and 'behind' in labels and 'noise ruler' in labels
        assert '71.0 (2 probes)' in labels  # the row's second-half mean
        assert '+20.0' in labels and '-10.5' in labels and '+1.0' in labels
        assert any(t.startswith('Ruler: 4.0 points') for t in labels)
        assert any('lr2e-5 is ahead of current by 20.0 points on this seed.' in t for t in labels)
        assert any('race again on seed 1234' in t for t in labels), 'always says it is one seed'
        order = [e.text for e in h.els(ui.label, None, 'runs')]
        assert order.index('Race verdict') < order.index('What the numbers show')
    env(scenario)


def _mk(base: Path) -> Path:
    base.mkdir(parents=True, exist_ok=True)
    return base


def test_no_race_verdict_for_a_run_that_is_not_a_race(env):
    async def scenario(h):
        base = _mk(h.tmp / 'runs')
        await open_path(h, base, make_run(base, 'runA'))
        assert 'Race verdict' not in h.labels('runs')
    env(scenario)


# ---------------------------------------------------------------------------------------------------------------------
# Runs tab: the AI's look at the samples
# ---------------------------------------------------------------------------------------------------------------------

def add_samples(path: Path, steps=(100, 200), per_step=8) -> None:
    folder = path / 'samples'
    folder.mkdir(exist_ok=True)
    for step in steps:
        for i in range(per_step):
            Image.new('RGB', (16, 16), 'gray').save(folder / f'sample_step{step:06d}_{i}.png')


def visual_flaws(h):
    from rulz_optimizer.ui import common as c
    knowledge, _ = c.get_knowledge()
    return knowledge, flawspot.visual_flaws(knowledge)


class FakeAsk:
    """flawspot.ask_flaws stand-in: records what it was sent, waits for the gate, answers with `answer`."""

    def __init__(self, answer=None, error=None):
        self.calls, self.answer, self.error, self.gate = [], answer, error, threading.Event()
        self.gate.set()

    def __call__(self, provider, knowledge, image_paths, model=None, timeout=600):
        self.calls.append((provider, [Path(p) for p in image_paths], model))
        self.gate.wait(8)
        if self.error:
            raise self.error
        return self.answer


def installed(env):
    env.monkeypatch.setattr(advisor, 'available', lambda: {p: Path('/bin/' + p) for p in advisor.PROVIDERS})


def thumb_boxes(h):
    return [e for e in h.els(ui.checkbox, lambda e: e.text.endswith('.png'), 'runs')]


async def open_spot_run(h, env_, **kw):
    base = _mk(h.tmp / 'runs')
    path = make_run(base, 'runA')
    add_samples(path, **kw)
    await open_path(h, base, path)
    await wait_for(lambda: LOOKING not in h.labels('runs'), what='the providers being found')
    return path


def ask_button(h):
    return h.button('Ask AI to look at these samples', 'runs')


def test_ai_look_starts_with_the_newest_step_and_the_first_six_ticked(env):
    installed(env)

    async def scenario(h):
        await open_spot_run(h, env)
        labels = h.labels('runs')
        assert 'Ask an AI to look at these images' in labels
        assert '6 of 6 images chosen.' in labels
        boxes = thumb_boxes(h)
        assert len(boxes) == 8 and [b.value for b in boxes] == [True] * 6 + [False] * 2
        assert all('step000200' in b.text for b in boxes), 'the newest step'
        # a seventh tick is refused
        boxes[6].set_value(True)
        assert boxes[6].value is False and any('At most 6 images' in n for n in h.notices())
        assert '6 of 6 images chosen.' in h.labels('runs')
        boxes[0].set_value(False)
        assert '5 of 6 images chosen.' in h.labels('runs')
    env(scenario)


def test_ai_look_always_confirms_and_cancel_sends_nothing(env):
    installed(env)
    fake = FakeAsk(flawspot.FlawAnswer('ok', []))
    env.monkeypatch.setattr(flawspot, 'ask_flaws', fake)

    async def scenario(h):
        await open_spot_run(h, env)
        provider = h.field('Provider', ui.select, 'runs')
        label = advisor.PROVIDER_LABELS[provider.value]
        for _ in range(2):  # nothing is remembered: it confirms again every time
            h.click(ask_button(h))
            await wait_for(lambda: h.open_dialogs(), what='the confirm')
            labels = h.dialog_labels()
            assert f'Send 6 images to {label}?' in labels
            company = advisor.PROVIDER_COMPANY[provider.value]
            assert (f"These 6 images leave this PC and go to {company}'s servers ({label}). Only the images and the "
                    "flaw list are sent.") in labels
            dialog = h.open_dialogs()[0]
            assert len([e for e in dialog.descendants() if getattr(e, 'tag', '') == 'img']) == 6
            h.click(h.dialog_button('Cancel'))
            await settle(0.1)
        assert fake.calls == []
    env(scenario)


def test_ai_look_sends_exactly_the_chosen_images_and_ticks_the_suggestions(env):
    installed(env)

    async def scenario(h):
        knowledge, flaws = visual_flaws(h)
        first, second = flaws[0], flaws[1]
        answer = flawspot.FlawAnswer('ok', [flawspot.Suggestion(first.id, [1, 2], 'Looks burned.'),
                                            flawspot.Suggestion(second.id, [3], 'Soft.')], '{"flaws": []}')
        fake = FakeAsk(answer)
        env.monkeypatch.setattr(flawspot, 'ask_flaws', fake)
        await open_spot_run(h, env)
        boxes = thumb_boxes(h)
        boxes[1].set_value(False)  # the second image stays home
        h.click(ask_button(h))
        await wait_for(lambda: h.open_dialogs(), what='the confirm')
        assert 'Send 5 images to ' in ' '.join(h.dialog_labels())
        h.click(h.dialog_button('Send'))
        await wait_for(lambda: any(t.endswith(' s') and ' in ' in t for t in h.labels('runs')), what='the answer')
        (provider, paths, _model) = fake.calls[0]
        assert provider == h.field('Provider', ui.select, 'runs').value
        assert [p.name for p in paths] == [b.text for b in boxes if b.value]
        assert len(paths) == 5 and all(p.is_file() for p in paths)
        labels = h.labels('runs')
        assert first.label in labels and second.label in labels and 'Looks burned.' in labels
        assert f'Seen in: {paths[0].name}, {paths[1].name}' in labels
        flaw_box = {b.text: b for b in h.els(ui.checkbox, None, 'runs')}
        assert flaw_box[first.label].value is False and flaw_box[second.label].value is False
        h.click(h.button('Add to my ticks', 'runs'))
        assert flaw_box[first.label].value is True and flaw_box[second.label].value is True
    env(scenario)


def test_ai_look_only_ticks_the_selected_suggestions(env):
    installed(env)

    async def scenario(h):
        knowledge, flaws = visual_flaws(h)
        answer = flawspot.FlawAnswer('ok', [flawspot.Suggestion(flaws[0].id, [1], 'a'),
                                            flawspot.Suggestion(flaws[1].id, [2], 'b')])
        env.monkeypatch.setattr(flawspot, 'ask_flaws', FakeAsk(answer))
        await open_spot_run(h, env)
        h.click(ask_button(h))
        await wait_for(lambda: h.open_dialogs(), what='the confirm')
        h.click(h.dialog_button('Send'))
        await wait_for(lambda: 'Add to my ticks' in [e.text for e in h.els(ui.button, None, 'runs')], what='the answer')
        # the suggestion boxes have no label: they are the checked ones that are not thumbnails or flaw ticks
        flaw_labels = {f.label for f in flaws}
        unlabelled = [e for e in h.els(ui.checkbox, lambda e: not e.text, 'runs')]
        assert len(unlabelled) == 2
        unlabelled[1].set_value(False)
        h.click(h.button('Add to my ticks', 'runs'))
        ticked = {b.text for b in h.els(ui.checkbox, None, 'runs') if b.text in flaw_labels and b.value}
        assert ticked == {flaws[0].label}
    env(scenario)


def test_ai_look_says_plainly_when_nothing_was_found_or_it_declined(env):
    installed(env)

    async def scenario(h):
        fake = FakeAsk(flawspot.FlawAnswer('ok', []))
        env.monkeypatch.setattr(flawspot, 'ask_flaws', fake)
        await open_spot_run(h, env)
        h.click(ask_button(h))
        await wait_for(lambda: h.open_dialogs(), what='the confirm')
        h.click(h.dialog_button('Send'))
        await wait_for(lambda: runs_page.AI_NONE_LINE in h.labels('runs'), what='no flaws')
        assert 'Add to my ticks' not in [e.text for e in h.els(ui.button, None, 'runs')]
        fake.answer = flawspot.FlawAnswer('declined', [], 'I cannot help with that.', 'The AI declined.')
        h.click(ask_button(h))
        await wait_for(lambda: h.open_dialogs(), what='the confirm')
        h.click(h.dialog_button('Send'))
        await wait_for(lambda: runs_page.AI_DECLINED_LINE in h.labels('runs'), what='declined')
        assert runs_page.AI_NONE_LINE not in h.labels('runs')
        assert 'I cannot help with that.' in h.labels('runs'), 'the raw text is folded under the answer'
        assert any(e.props.get('label') == "Show the AI's raw answer" for e in h.els(ui.expansion, None, 'runs'))
        fake.answer = flawspot.FlawAnswer('failed', [], '', 'Codex is not signed in. Run codex login.')
        h.click(ask_button(h))
        await wait_for(lambda: h.open_dialogs(), what='the confirm')
        h.click(h.dialog_button('Send'))
        await wait_for(lambda: 'Codex is not signed in. Run codex login. Nothing is ticked.' in h.labels('runs'),
                       what='failed')
    env(scenario)


def test_ai_look_unreadable_image_error_is_shown(env):
    installed(env)

    async def scenario(h):
        env.monkeypatch.setattr(flawspot, 'ask_flaws', FakeAsk(error=ValueError('Could not read the image a.png.')))
        await open_spot_run(h, env)
        h.click(ask_button(h))
        await wait_for(lambda: h.open_dialogs(), what='the confirm')
        h.click(h.dialog_button('Send'))
        await wait_for(lambda: 'Could not read the image a.png.' in h.labels('runs'), what='the error')
        assert ask_button(h).enabled
    env(scenario)


def test_ai_look_runs_off_the_ui_thread_and_a_late_answer_for_another_run_is_dropped(env):
    installed(env)
    fake = FakeAsk(flawspot.FlawAnswer('ok', []))
    fake.gate.clear()
    env.monkeypatch.setattr(flawspot, 'ask_flaws', fake)

    async def scenario(h):
        await open_spot_run(h, env)
        h.click(ask_button(h))
        await wait_for(lambda: h.open_dialogs(), what='the confirm')
        h.click(h.dialog_button('Send'))
        await wait_for(lambda: fake.calls, what='the call')
        assert 'Waiting for the answer. This can take a few minutes.' in h.labels('runs')
        assert not ask_button(h).enabled
        h.field('Run', ui.select, 'runs').set_value(None)  # another run (here none) is opened meanwhile
        await settle(0.2)
        fake.gate.set()
        await settle(0.4)
        assert runs_page.AI_NONE_LINE not in h.labels('runs')
    env(scenario)


def test_ai_look_needs_an_installed_provider(env):
    env.monkeypatch.setattr(advisor, 'available', lambda: {p: None for p in advisor.PROVIDERS})
    fake = FakeAsk(flawspot.FlawAnswer('ok', []))
    env.monkeypatch.setattr(flawspot, 'ask_flaws', fake)

    async def scenario(h):
        await open_spot_run(h, env)
        h.click(ask_button(h))
        await wait_for(lambda: any('Choose a provider' in n for n in h.notices()), what='the notice')
        assert not h.open_dialogs() and fake.calls == []
    env(scenario)


def test_ai_look_with_no_images_says_so(env):
    installed(env)

    async def scenario(h):
        base = _mk(h.tmp / 'runs')
        await open_path(h, base, make_run(base, 'runA'))
        assert 'This run has no probe or sample images to look at.' in h.labels('runs')
        assert not any(e.text == 'Ask AI to look at these samples' for e in h.els(ui.button, None, 'runs'))
    env(scenario)


# ---------------------------------------------------------------------------------------------------------------------
# Fix round: double send, closed page, stale plan, race export guards, provider lookup
# ---------------------------------------------------------------------------------------------------------------------

def test_two_rapid_asks_give_one_dialog_and_one_send(env):
    installed(env)
    fake = FakeAsk(flawspot.FlawAnswer('ok', []))
    env.monkeypatch.setattr(flawspot, 'ask_flaws', fake)

    async def scenario(h):
        await open_spot_run(h, env)
        btn = ask_button(h)
        h.click(btn)
        h.click(btn)
        await wait_for(lambda: h.open_dialogs(), what='the confirm')
        await settle(0.2)
        assert len(h.open_dialogs()) == 1
        assert not ask_button(h).enabled
        h.click(h.dialog_button('Send'))
        await wait_for(lambda: runs_page.AI_NONE_LINE in h.labels('runs'), what='the answer')
        assert len(fake.calls) == 1 and ask_button(h).enabled
        # Cancel gives the button back
        h.click(ask_button(h))
        await wait_for(lambda: h.open_dialogs(), what='the confirm')
        h.click(h.dialog_button('Cancel'))
        await wait_for(lambda: ask_button(h).enabled, what='Ask enabled again')
        assert len(fake.calls) == 1
    env(scenario)


def test_providers_are_looked_up_off_the_ui_thread_and_ask_waits_for_them(env):
    gate = threading.Event()
    seen = []
    main = threading.get_ident()  # the event loop thread (the Advisor page looks too, on it, as the page builds)

    def slow_available():
        if threading.get_ident() == main:
            return {p: Path('/bin/' + p) for p in advisor.PROVIDERS}
        seen.append(threading.get_ident())
        gate.wait(8)
        return {p: Path('/bin/' + p) for p in advisor.PROVIDERS}

    env.monkeypatch.setattr(advisor, 'available', slow_available)

    async def scenario(h):
        base = _mk(h.tmp / 'runs')
        path = make_run(base, 'runA')
        add_samples(path)
        await open_path(h, base, path)
        await wait_for(lambda: seen, what='the lookup in a worker thread')
        assert LOOKING in h.labels('runs') and not ask_button(h).enabled
        gate.set()
        await wait_for(lambda: ask_button(h).enabled, what='Ask enabled')
        assert LOOKING not in h.labels('runs')
        assert h.field('Provider', ui.select, 'runs').value in advisor.PROVIDERS
    env(scenario)


def test_closed_page_cancels_a_running_dataset_check(env):
    with_trainer(env, env.tmp)
    env.monkeypatch.setattr(bridge, 'dataset_check_report', lambda inst, folder: {'ok': True, 'report': None})
    fake = FakeRun()
    env.monkeypatch.setattr(bridge, 'dataset_check_run', fake)

    async def scenario(h):
        await scan_only(h)
        await wait_for(lambda: recommend_page.NO_CHECK_LINE in check_labels(h), what='no check yet')
        h.click(h.button("Run the trainer's dataset check", 'recommend'))
        await wait_for(lambda: h.open_dialogs(), what='the confirm')
        h.click(h.dialog_button('Run the check'))
        await wait_for(lambda: fake.started.is_set(), what='the run')
        (bar,) = h.els(ui.linear_progress, None, 'recommend')
        folder_col = bar.parent_slot.parent
        folder_col.parent_slot.parent.delete()  # the check's box goes, as with a closed page
        await wait_for(lambda: fake.saw_cancel, what='the helper being told to stop')
    env(scenario)


def test_race_buttons_go_off_at_once_when_a_box_changes(env):
    async def scenario(h):
        await recommend_klein(h)
        await open_race(h)
        save = h.dialog_button('Save race config')
        assert save.enabled
        dialog_boxes(h)['lr2e-5'].set_value(False)
        assert not save.enabled, 'off before the new plan is worked out'
        h.click(save)  # a click now must not submit the old plan
        await settle(0.05)
        await wait_for(lambda: h.dialog_button('Save race config').enabled, what='the new plan')
        assert any(t.startswith('Rows: current, lr1e-4, twin.') for t in h.dialog_labels())
        assert not export_file(h, JOB).exists()
    env(scenario)


class SlowQueue:
    def __init__(self, result=(True, 'Queued.')):
        self.calls, self.gate, self.result = [], threading.Event(), result

    def __call__(self, inst, path, who):
        self.calls.append(Path(path))
        self.gate.wait(8)
        return self.result


def test_race_export_stops_when_the_page_changed_after_the_replace_question(env):
    with_trainer(env, env.tmp)
    q = SlowQueue()
    q.gate.set()
    env.monkeypatch.setattr(bridge, 'queue_local', q)

    async def scenario(h):
        await recommend_klein(h)
        target = export_file(h, JOB)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text('mine: true\n', encoding='utf-8')
        await open_race(h)
        h.click(h.dialog_button('Queue locally'))
        await wait_for(lambda: any(t.startswith('Replace ') for t in h.dialog_labels()), what='the replace question')
        h.state.rec = None  # the page changed while it was open
        h.click(h.dialog_button('Replace'))
        await wait_for(lambda: recommend_page.PAGE_CHANGED_LINE in h.labels('recommend'), what='the stop')
        assert q.calls == []
        assert target.read_text(encoding='utf-8') == 'mine: true\n'  # nothing written after the change
    env(scenario)


def test_race_vast_validates_first_and_uses_the_plans_folders(env):
    with_trainer(env, env.tmp)
    calls = []
    answer = {'valid': (True, 'Valid.')}
    env.monkeypatch.setattr(bridge, 'validate', lambda inst, path: calls.append(('validate', Path(path))) or answer['valid'])
    env.monkeypatch.setattr(bridge, 'queue_vast', lambda inst, path, job, folders: calls.append(('vast', Path(path), job, list(folders))) or (True, 'Queued.'))

    async def scenario(h):
        ds = await recommend_klein(h)
        await open_race(h)
        from types import SimpleNamespace
        h.state.scan = SimpleNamespace(folders=[h.tmp / 'elsewhere'], images=[])  # the page's folders move on
        h.click(h.dialog_button('Queue on vast.ai'))
        await wait_for(lambda: len(calls) == 2, what='validate then queue')
        assert [c[0] for c in calls] == ['validate', 'vast']
        assert calls[1][3] == [ds] and calls[1][2] == JOB
    env(scenario)


def test_race_vast_refusal_is_shown_and_nothing_is_queued(env):
    with_trainer(env, env.tmp)
    calls = []
    env.monkeypatch.setattr(bridge, 'validate', lambda inst, path: (False, 'bad race: x'))
    env.monkeypatch.setattr(bridge, 'queue_vast', lambda *a: calls.append(a) or (True, 'Queued.'))

    async def scenario(h):
        await recommend_klein(h)
        await open_race(h)
        dialog_boxes(h)[recommend_page.RACE_SECOND_LINE].set_value(True)
        h.click(h.dialog_button('Queue on vast.ai'))
        await wait_for(lambda: 'Not queued: RulZ AI Trainer does not accept this config.' in ' '.join(h.labels('recommend')),
                       what='the refusal')
        assert 'bad race: x' in ' '.join(h.labels('recommend')) and calls == []
        assert not export_file(h, JOB + '_s2').exists(), 'no second-seed copy after a failed action'
    env(scenario)


def test_race_export_blocks_other_exports_while_it_runs(env):
    with_trainer(env, env.tmp)
    q = SlowQueue()
    env.monkeypatch.setattr(bridge, 'queue_local', q)

    async def scenario(h):
        await recommend_klein(h)
        await open_race(h)
        h.click(h.dialog_button('Queue locally'))
        await wait_for(lambda: q.calls, what='the queue call')
        assert not h.button('Save YAML', 'recommend').enabled
        assert all(not b.enabled for b in race_buttons(h))
        assert not h.open_dialogs() and len(q.calls) == 1
        q.gate.set()
        await wait_for(lambda: h.button('Save YAML', 'recommend').enabled, what='buttons back')
        assert all(b.enabled for b in race_buttons(h))
    env(scenario)


def test_race_failed_primary_writes_no_second_seed_copy(env):
    with_trainer(env, env.tmp)
    q = SlowQueue((False, 'Could not queue.'))
    q.gate.set()
    env.monkeypatch.setattr(bridge, 'queue_local', q)

    async def scenario(h):
        await recommend_klein(h)
        await open_race(h)
        dialog_boxes(h)[recommend_page.RACE_SECOND_LINE].set_value(True)
        h.click(h.dialog_button('Queue locally'))
        await wait_for(lambda: 'Could not queue.' in ' '.join(h.labels('recommend')), what='the failure')
        assert export_file(h, JOB).exists() and not export_file(h, JOB + '_s2').exists()
    env(scenario)
