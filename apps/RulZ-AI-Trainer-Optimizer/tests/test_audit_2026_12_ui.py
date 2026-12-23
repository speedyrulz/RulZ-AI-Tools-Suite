"""UI audit 2026-12: busy guards, stale results, overwrite prompts, blocking calls, keyboard access, chart look.

The page tests drive the real pages through NiceGUI's user simulation (no browser). pytest has no asyncio plugin in CI,
so each scenario runs with asyncio.run().
"""
import asyncio
import shutil
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from nicegui import ui
from nicegui.testing.user_interaction import UserInteraction
from nicegui.testing.user_simulation import user_simulation
from PIL import Image

from rulz_optimizer import advisor, bridge, dataset_scan, recommend, runs, settings
from rulz_optimizer.ui import common, runs_page, theme

FIXTURE_RUN = Path(__file__).parent / 'fixtures' / 'run'


# ---------------------------------------------------------------------------------------------------------------------
# Harness
# ---------------------------------------------------------------------------------------------------------------------

def ancestors(el):
    while el is not None:
        yield el
        slot = getattr(el, 'parent_slot', None)
        el = slot.parent if slot is not None else None


def in_tab(el, name):
    return any(isinstance(a, ui.tab_panel) and a.props.get('name') == name for a in ancestors(el))


def shown(el):
    return all(a.visible for a in ancestors(el))


class Harness:
    def __init__(self, user, states, tmp):
        self.user, self.states, self.tmp = user, states, tmp
        self.loop_thread = threading.get_ident()

    @property
    def state(self):
        return self.states[0]

    def els(self, kind, pred=None, tab=None):
        return [e for e in list(self.user.client.elements.values())
                if isinstance(e, kind) and not e.is_deleted and (tab is None or in_tab(e, tab)) and (pred is None or pred(e))]

    def button(self, text, tab=None, within=None):
        found = [e for e in self.els(ui.button, lambda e: e.text == text, tab)
                 if within is None or within in list(ancestors(e))]
        assert len(found) == 1, f'{len(found)} buttons {text!r} in {tab}'
        return found[0]

    def field(self, label, kind, tab):
        found = self.els(kind, lambda e: e.props.get('label') == label, tab)
        assert len(found) == 1, f'{len(found)} fields {label!r}'
        return found[0]

    def click(self, el):
        UserInteraction(self.user, {el}, None).click()

    def trigger(self, el, event):
        UserInteraction(self.user, {el}, None).trigger(event)

    def labels(self, tab):
        return [e.text for e in self.els(ui.label, None, tab) if shown(e)]

    def open_dialogs(self):
        return [d for d in self.els(ui.dialog) if d.value]

    def dialog_button(self, text):
        for dialog in self.open_dialogs():
            for el in dialog.descendants():
                if isinstance(el, ui.button) and el.text == text:
                    return el
        raise AssertionError(f'no open dialog with a {text!r} button')

    def dialog_labels(self):
        return [e.text for d in self.open_dialogs() for e in d.descendants() if isinstance(e, ui.label)]

    def notices(self):
        return list(self.user.notify.messages)


async def wait_for(cond, timeout=8.0, what='condition'):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return
        await asyncio.sleep(0.02)
    raise AssertionError(f'timed out waiting for {what}')


async def settle(seconds=0.3):
    await asyncio.sleep(seconds)


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv('RULZ_OPT_CONFIG_DIR', str(tmp_path / 'cfg'))
    settings.reset()
    cfg = settings.get()
    cfg.look_chosen = True
    cfg.export_dir = str(tmp_path / 'export')
    monkeypatch.setattr(common, 'get_trainer', lambda: None)
    monkeypatch.setattr(runs, 'default_roots', lambda trainer: [])
    states = []

    class CapturedState(common.AppState):
        def __init__(self):
            super().__init__()
            states.append(self)

    monkeypatch.setattr(common, 'AppState', CapturedState)

    def drive(scenario, root=None):
        async def main():
            async with user_simulation(root=root or common.build_main_page) as user:
                await user.open('/')
                await scenario(Harness(user, states, tmp_path))
        asyncio.run(main())

    drive.tmp = tmp_path
    drive.monkeypatch = monkeypatch
    yield drive
    settings.reset()


def with_trainer(env, tmp_path):
    trainer = SimpleNamespace(root=tmp_path / 'trainer', version='9.9', python=Path(sys.executable))
    env.monkeypatch.setattr(common, 'get_trainer', lambda: trainer)
    # the Recommend tab reads the trainer's saved dataset check after a scan: the fake trainer has none (and must not
    # start a real helper process)
    env.monkeypatch.setattr(bridge, 'dataset_check_report', lambda inst, folder: {'ok': True, 'report': None})
    return trainer


def make_run(base: Path, name: str) -> Path:
    path = base / name
    shutil.copytree(FIXTURE_RUN, path)
    config = path / 'config.yaml'
    config.write_text(config.read_text(encoding='utf-8').replace('job_name: example', f'job_name: {name}'),
                      encoding='utf-8')
    return path


async def find_runs(h, base):
    h.field('Another folder to search (a run folder or a folder of runs)', ui.input, 'runs').set_value(str(base))
    h.click(h.button('Find runs', 'runs'))
    select = h.field('Run', ui.select, 'runs')
    await wait_for(lambda: bool(select.options), what='the run list')
    return select


async def open_run_and_propose(h, base, name='runA'):
    select = await find_runs(h, base)
    select.set_value(str(base / name))
    await wait_for(lambda: 'What the numbers show' in h.labels('runs'), what='the run page')
    h.click(h.button('Propose fixes', 'runs'))
    await wait_for(lambda: 'Export the next config' in h.labels('runs'), what='the export panel')


def runs_buttons(h):
    return {t: h.button(t, 'runs') for t in ('Save YAML', 'Validate', 'Queue locally', 'Queue on vast.ai')}


async def recommend_ready(h):
    ds = h.tmp / 'myphotos'
    ds.mkdir()
    Image.new('RGB', (32, 40), 'red').save(ds / 'one.png')
    (ds / 'one.txt').write_text('myphotos, portrait', encoding='utf-8')
    h.field('Dataset folders', ui.textarea, 'recommend').set_value(str(ds))
    h.click(h.button('Scan folders', 'recommend'))
    await wait_for(lambda: h.state.scan is not None, what='the scan')
    h.click(h.button('Recommend settings', 'recommend'))
    await wait_for(lambda: h.state.rec is not None, what='the recommendation')
    await settle(0.1)
    return ds


class Gate:
    """A blocking stand-in: records its calls and waits until released (it runs in a worker thread)."""

    def __init__(self, result=None):
        self.event, self.calls, self.result = threading.Event(), [], result

    def __call__(self, *args, **kwargs):
        self.calls.append(args)
        self.event.wait(8)
        return self.result


# ---------------------------------------------------------------------------------------------------------------------
# B10 / G1 / G2: theme and chart (pure)
# ---------------------------------------------------------------------------------------------------------------------

def test_b10_look_change_reaches_every_listener_even_when_one_removes_itself():
    look = theme.PageLook.__new__(theme.PageLook)
    look.dark = SimpleNamespace(value=True, set_value=lambda v: None)
    look._listeners = []
    seen = []

    def deleted_chart(light):
        look.off(deleted_chart)

    def live_chart(light):
        seen.append(light)

    look.on_change(deleted_chart)
    look.on_change(live_chart)
    look.set(True, save=False)
    assert seen == [True]
    assert look._listeners == [live_chart]


def test_g2_subtle_tokens_follow_the_design_guide():
    assert theme.token('subtle-border') == 'rgba(255, 255, 255, .08)'
    assert theme.token('subtle', light=True) == 'rgba(0, 0, 0, .04)'
    assert theme.token('subtle-border', light=True) == 'rgba(0, 0, 0, .08)'


def race_run(tmp_path, winner='b'):
    path = tmp_path / 'racerun'
    path.mkdir()
    (path / 'config.yaml').write_text('job_name: racerun\nmodel_arch: krea2\n', encoding='utf-8')
    rows = ['{"step": 100, "racer": "a", "combined_norm_ema": 50, "face_norm": 60, "body_norm": 40}',
            '{"step": 100, "racer": "b", "combined_norm_ema": 70, "face_norm": 80, "body_norm": 60}',
            '{"step": 200, "racer": "a", "combined_norm_ema": 55, "face_norm": 65, "body_norm": 45}',
            '{"step": 200, "racer": "b", "combined_norm_ema": 75, "face_norm": 85, "body_norm": 65}']
    (path / 'likeness.jsonl').write_text('\n'.join(rows) + '\n', encoding='utf-8')
    (path / 'race.json').write_text('{"winner": "%s"}' % winner, encoding='utf-8')
    (path / 'probes').mkdir()
    for racer in ('a', 'b'):
        for step in (100, 200):
            Image.new('RGB', (8, 8)).save(path / 'probes' / f'{racer}_step{step:06d}_face_0.png')
    return runs.load_run(path)


def test_g1_chart_lines_never_use_the_red_link_colour():
    run = runs.load_run(FIXTURE_RUN)
    for light in (False, True):
        opts = runs_page.chart_options(run, light)
        muted, text = theme.token('muted', light), theme.token('text', light)
        face, body, combined = opts['series']
        assert face['lineStyle'] == {'color': muted, 'width': 1.5, 'type': 'solid'}
        assert body['lineStyle'] == {'color': muted, 'width': 1.5, 'type': 'dashed'}
        assert combined['lineStyle'] == {'color': text, 'width': 2.5, 'type': 'solid'}
        assert len({s['symbol'] for s in opts['series']}) == 3  # the markers still tell the lines apart
        assert theme.token('link', light) not in str(opts)


def test_b4_chart_plots_only_the_winning_racer(tmp_path):
    run = race_run(tmp_path)
    face = runs_page.chart_options(run)['series'][0]['data']
    assert face == [[100, 80.0], [200, 85.0]]  # not zigzagging 60, 80, 65, 85
    assert 'RulZ AI Trainer picked (its best probe): b' in runs_page.chart_note(run)
    assert runs_page.chart_note(runs.load_run(FIXTURE_RUN)) == ''
    import dataclasses
    running = runs_page.chart_note(dataclasses.replace(run, race={**(run.race or {}), 'winner': None}))
    assert 'the row that probed last' in running and 'picked' not in running


def test_b4_best_checkpoint_images_come_from_the_winning_racer(tmp_path):
    run = race_run(tmp_path)
    best = runs.best_points(run)['face']
    step, images = runs_page.best_images(run, best)
    assert step == 200
    assert [p.name for p in images] == ['b_step000200_face_0.png']


# ---------------------------------------------------------------------------------------------------------------------
# B12: job name check
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('name', ['', ' ', '-x', '.x', '..', 'CON', 'con', 'con.txt', 'NUL', 'aux.yaml', 'COM1', 'lpt9',
                                  'com3.x', 'a b', 'a/b', 'name.', 'bad:name'])
def test_b12_bad_job_names_are_refused(name):
    assert common.job_name_problem(name)


@pytest.mark.parametrize('name', ['lora_krea2', 'my-job.v2', 'a', 'COM10', 'console', 'nullable', 'lpt0', 'x-.y'])
def test_b12_good_job_names_pass(name):
    assert common.job_name_problem(name) is None


# ---------------------------------------------------------------------------------------------------------------------
# Runs tab
# ---------------------------------------------------------------------------------------------------------------------

def test_b8_double_click_queue_locally_queues_once(env):
    tmp = env.tmp
    base = tmp / 'runs'
    base.mkdir()
    make_run(base, 'runA')
    with_trainer(env, tmp)
    gate = Gate((True, 'queued'))
    env.monkeypatch.setattr(bridge, 'queue_local', gate)

    async def scenario(h):
        await open_run_and_propose(h, base)
        queue = runs_buttons(h)['Queue locally']
        h.click(queue)
        await settle(0.15)
        h.click(queue)
        await settle(0.15)
        assert len(gate.calls) == 1, f'queued {len(gate.calls)} times'
        gate.event.set()
        await settle(0.3)
        assert len(gate.calls) == 1
        assert queue.enabled, 'the buttons come back when the action is over'
    env(scenario)


def test_b9_a_slow_run_load_does_not_render_over_a_newer_pick(env):
    base = env.tmp / 'runs'
    base.mkdir()
    for name in ('runA', 'runB'):
        make_run(base, name)
    original = runs.load_run
    gate_a = threading.Event()

    def slow_a(path):
        if Path(path).name == 'runA':
            gate_a.wait(8)
        return original(path)

    env.monkeypatch.setattr(runs, 'load_run', slow_a)

    async def scenario(h):
        select = await find_runs(h, base)
        select.set_value(str(base / 'runA'))
        await settle(0.1)
        select.set_value(str(base / 'runB'))
        await wait_for(lambda: 'runB' in h.labels('runs'), what='run B')
        gate_a.set()
        await settle(0.6)
        titles = h.labels('runs')
        assert 'runA' not in titles, 'the slow run A rendered over run B'
        assert 'runB' in titles
        assert h.state.run.job == 'runB'
    env(scenario)


def test_b9_failed_load_and_a_new_find_drop_the_previous_run(env):
    base = env.tmp / 'runs'
    base.mkdir()
    for name in ('runA', 'runB'):
        make_run(base, name)
    original = runs.load_run

    def broken_b(path):
        if Path(path).name == 'runB':
            raise OSError('disk gone')
        return original(path)

    env.monkeypatch.setattr(runs, 'load_run', broken_b)

    async def scenario(h):
        select = await find_runs(h, base)
        select.set_value(str(base / 'runA'))
        await wait_for(lambda: h.state.run is not None, what='run A')
        select.set_value(str(base / 'runB'))
        await settle(0.5)
        assert h.state.run is None and h.state.findings == [] and h.state.proposals == [], 'run A stayed as the context'
        assert any('Could not read this run' in t for t in h.labels('runs'))
        select.set_value(str(base / 'runA'))
        await wait_for(lambda: h.state.run is not None, what='run A again')
        h.click(h.button('Find runs', 'runs'))
        await settle(0.5)
        assert h.state.run is None, 'a new Find keeps the old run as the context'
        assert 'What the numbers show' not in h.labels('runs')
    env(scenario)


def test_b9_a_render_error_shows_the_banner_not_half_a_page(env):
    base = env.tmp / 'runs'
    base.mkdir()
    make_run(base, 'runA')

    def boom(run, light=False):
        raise ValueError('chart exploded')

    env.monkeypatch.setattr(runs_page, 'chart_options', boom)

    async def scenario(h):
        select = await find_runs(h, base)
        select.set_value(str(base / 'runA'))
        await settle(0.8)
        labels = h.labels('runs')
        assert any('Could not read this run' in t and 'chart exploded' in t for t in labels)
        assert 'What the numbers show' not in labels
        assert h.state.run is None
    env(scenario)


def test_b11_image_names_cannot_break_or_inject_attributes(env):
    run_dir = env.tmp / 'run'
    run_dir.mkdir()
    name = 'a" tabindex="9" b.png'  # a legal name on Linux
    run = SimpleNamespace(path=run_dir)

    def root():
        runs_page.probe_images(run, [run_dir / name])

    async def scenario(h):
        img = h.els(ui.element, lambda e: e.tag == 'img')[0]
        assert img.props['alt'] == name
        assert img.props.get('tabindex') != '9'
    env(scenario, root)


def test_b11_image_element_keeps_any_text_as_attribute_value(env):
    tricky = 'x\\Nb "q" it\'s'

    def root():
        common.image_element('/a.png', tricky, loading='lazy')
        common.conf_chip('REP')

    async def scenario(h):
        img = h.els(ui.element, lambda e: e.tag == 'img')[0]
        assert img.props['alt'] == tricky and img.props['src'] == '/a.png' and img.props['loading'] == 'lazy'
    env(scenario, root)


def test_b11_conf_chip_label_with_quotes(env):
    env.monkeypatch.setitem(common.CONF_HELP, 'REP', 'say "hi" \\N here')

    def root():
        common.conf_chip('REP')

    async def scenario(h):
        chip = h.els(ui.element, lambda e: e.tag == 'span')[0]
        assert chip.props['aria-label'] == 'say "hi" \\N here'
    env(scenario, root)


def test_b12_save_asks_before_replacing_a_file_on_the_runs_tab(env):
    tmp = env.tmp
    base = tmp / 'runs'
    base.mkdir()
    make_run(base, 'runA')
    export_dir = tmp / 'export'
    export_dir.mkdir()
    target = export_dir / 'myjob.yaml'
    target.write_text('mine', encoding='utf-8')

    async def scenario(h):
        await open_run_and_propose(h, base)
        h.field('Job name', ui.input, 'runs').set_value('myjob')
        save = runs_buttons(h)['Save YAML']
        h.click(save)
        await wait_for(lambda: h.open_dialogs(), what='the replace question')
        assert 'Replace myjob.yaml?' in h.dialog_labels()
        assert target.read_text(encoding='utf-8') == 'mine'
        h.click(h.dialog_button('Cancel'))
        await settle(0.3)
        assert target.read_text(encoding='utf-8') == 'mine', 'Cancel replaced the file'
        h.click(save)
        await wait_for(lambda: h.open_dialogs(), what='the replace question again')
        h.click(h.dialog_button('Replace'))
        await wait_for(lambda: target.read_text(encoding='utf-8') != 'mine', what='the replaced file')
        # this app wrote it in this page and nobody touched it since, so saving again needs no question
        h.click(save)
        await settle(0.6)  # the file stamp can stay the same within one clock tick, so wait instead of polling it
        assert not h.open_dialogs(), 'an unchanged file of this page asked again'
        assert save.enabled
        # another program changes it: the question comes back and the file is kept until the user says so
        target.write_text('mine again', encoding='utf-8')
        h.click(save)
        await wait_for(lambda: h.open_dialogs(), what='the replace question after an outside change')
        assert 'Replace myjob.yaml?' in h.dialog_labels()
        assert target.read_text(encoding='utf-8') == 'mine again'
        h.click(h.dialog_button('Cancel'))
        await settle(0.3)
        assert target.read_text(encoding='utf-8') == 'mine again', 'an outside change was replaced silently'
    env(scenario)


@pytest.mark.parametrize('bad', ['-job', '.job', 'CON', 'nul.txt'])
def test_b12_bad_job_name_writes_nothing_on_the_runs_tab(env, bad):
    base = env.tmp / 'runs'
    base.mkdir()
    make_run(base, 'runA')

    async def scenario(h):
        await open_run_and_propose(h, base)
        h.field('Job name', ui.input, 'runs').set_value(bad)
        h.click(runs_buttons(h)['Save YAML'])
        await settle(0.5)
        assert sorted(p.name for p in (env.tmp / 'export').glob('*')) == [], 'a file was written'
        assert any('Job name' in m for m in h.notices())
    env(scenario)


def test_b13_zoom_dialogs_are_deleted_when_they_close(env):
    def root():
        pass

    async def scenario(h):
        with h.user.client:
            for _ in range(3):
                runs_page._zoom('/x.png')
        dialogs = h.els(ui.dialog)
        assert len(dialogs) == 3
        for dialog in dialogs:
            h.trigger(dialog, 'hide')
        await settle(0.1)
        assert h.els(ui.dialog) == [], 'closed zoom dialogs pile up'
    env(scenario, root)


def test_b19_probe_images_work_from_the_keyboard(env):
    run_dir = env.tmp / 'run'
    (run_dir / 'probes').mkdir(parents=True)
    image = run_dir / 'probes' / 'step000100_face_0.png'
    Image.new('RGB', (8, 8)).save(image)
    run = SimpleNamespace(path=run_dir)

    def root():
        runs_page.probe_images(run, [image])

    async def scenario(h):
        img = h.els(ui.element, lambda e: e.tag == 'img')[0]
        assert img.props.get('tabindex') == 0
        assert img.props.get('role') == 'button'
        assert img.props.get('aria-label') == 'Enlarge step000100_face_0.png'
        h.trigger(img, 'keydown.enter')
        await settle(0.1)
        assert len(h.open_dialogs()) == 1
        assert any(l.type.startswith('keydown.space') for l in img._event_listeners.values())
    env(scenario, root)


def test_b16_double_click_open_trainer_starts_once_on_the_runs_tab(env):
    tmp = env.tmp
    base = tmp / 'runs'
    base.mkdir()
    make_run(base, 'runA')
    with_trainer(env, tmp)
    gate = Gate('started')
    env.monkeypatch.setattr(bridge, 'open_webui', gate)
    env.monkeypatch.setattr(common, 'WEBUI_COOLDOWN_S', 0.2)

    async def scenario(h):
        await open_run_and_propose(h, base)
        button = h.button('Open RulZ AI Trainer', 'runs')
        h.click(button)
        await settle(0.15)
        h.click(button)
        await settle(0.15)
        assert len(gate.calls) == 1
        gate.event.set()
        await settle(0.1)
        assert not button.enabled, 'still disabled right after the start'
        h.click(button)
        await settle(0.1)
        assert len(gate.calls) == 1
        await wait_for(lambda: button.enabled, what='the button to come back')
    env(scenario)


def test_b15_runs_queue_checks_dataset_folders_off_the_event_loop(env):
    tmp = env.tmp
    base = tmp / 'runs'
    base.mkdir()
    make_run(base, 'runA')
    with_trainer(env, tmp)
    threads = []
    original = runs_page.run_datasets

    def spy(*args):
        threads.append(threading.get_ident())
        return original(*args)

    env.monkeypatch.setattr(runs_page, 'run_datasets', spy)
    env.monkeypatch.setattr(bridge, 'queue_vast', lambda *a: (True, 'queued'))

    async def scenario(h):
        await open_run_and_propose(h, base)
        h.click(runs_buttons(h)['Queue on vast.ai'])
        await wait_for(lambda: threads, what='the dataset check')
        assert threads[0] != h.loop_thread, 'is_dir on the event loop thread'
    env(scenario)


# ---------------------------------------------------------------------------------------------------------------------
# Recommend tab
# ---------------------------------------------------------------------------------------------------------------------

def test_b14_a_model_change_clears_the_old_result_and_the_export_card(env):
    async def scenario(h):
        await recommend_ready(h)
        save = h.button('Save YAML', 'recommend')
        assert shown(save) and 'Recommended settings' in h.labels('recommend')
        model = h.field('Model', ui.select, 'recommend')
        other = next(k for k in model.options if k != model.value)
        model.set_value(other)
        await settle(0.2)
        assert h.state.rec is None
        assert 'Recommended settings' not in h.labels('recommend'), 'the old table stays'
        assert not shown(save), 'the Export card stays'
    env(scenario)


def test_b14_a_new_scan_clears_the_old_result_and_the_export_card(env):
    async def scenario(h):
        await recommend_ready(h)
        save = h.button('Save YAML', 'recommend')
        h.click(h.button('Scan folders', 'recommend'))
        await wait_for(lambda: h.state.rec is None, what='the cleared recommendation')
        await settle(0.2)
        assert 'Recommended settings' not in h.labels('recommend')
        assert not shown(save)
    env(scenario)


def test_b14_recommend_is_off_while_a_scan_runs_and_scan_while_recommending(env):
    ds = env.tmp / 'photos'
    ds.mkdir()
    Image.new('RGB', (16, 16)).save(ds / 'a.png')
    scan_gate = threading.Event()
    original_scan = dataset_scan.scan
    original_recommend = recommend.recommend
    rec_gate = threading.Event()
    rec_calls = []

    def slow_scan(*args):
        scan_gate.wait(8)
        return original_scan(*args)

    def slow_recommend(*args):
        rec_calls.append(args)
        rec_gate.wait(8)
        return original_recommend(*args)

    env.monkeypatch.setattr(dataset_scan, 'scan', slow_scan)
    env.monkeypatch.setattr(recommend, 'recommend', slow_recommend)

    async def scenario(h):
        h.field('Dataset folders', ui.textarea, 'recommend').set_value(str(ds))
        scan_btn, rec_btn = h.button('Scan folders', 'recommend'), h.button('Recommend settings', 'recommend')
        h.click(scan_btn)
        await settle(0.2)
        assert not rec_btn.enabled, 'Recommend can start while a scan runs'
        scan_gate.set()
        await wait_for(lambda: h.state.scan is not None, what='the scan')
        await settle(0.1)
        assert rec_btn.enabled and scan_btn.enabled
        h.click(rec_btn)
        await wait_for(lambda: rec_calls, what='the recommendation to start')
        assert not scan_btn.enabled, 'Scan can start while recommending'
        # the model changes while the recommendation runs: its result is for another model and is dropped
        model = h.field('Model', ui.select, 'recommend')
        model.set_value(next(k for k in model.options if k != model.value))
        rec_gate.set()
        await settle(0.5)
        assert h.state.rec is None, 'a stale recommendation was stored'
        assert not shown(h.button('Save YAML', 'recommend'))
    env(scenario)


def test_b15_scan_checks_folders_off_the_event_loop(env):
    ds = env.tmp / 'photos'
    ds.mkdir()
    Image.new('RGB', (16, 16)).save(ds / 'a.png')
    seen = []
    original = Path.is_dir

    def spy(self):
        if self == ds:
            seen.append(threading.get_ident())
        return original(self)

    async def scenario(h):
        h.field('Dataset folders', ui.textarea, 'recommend').set_value(str(ds))
        env.monkeypatch.setattr(Path, 'is_dir', spy)
        h.click(h.button('Scan folders', 'recommend'))
        await wait_for(lambda: h.state.scan is not None, what='the scan')
        assert seen and h.loop_thread not in seen, 'is_dir on the event loop thread'
    env(scenario)


def test_b12_save_asks_before_replacing_a_file_on_the_recommend_tab(env):
    export_dir = env.tmp / 'export'
    export_dir.mkdir()

    async def scenario(h):
        await recommend_ready(h)
        job = h.field('Job name', ui.input, 'recommend')
        job.set_value('mine')
        target = export_dir / 'mine.yaml'
        target.write_text('keep me', encoding='utf-8')
        save = h.button('Save YAML', 'recommend')
        h.click(save)
        await wait_for(lambda: h.open_dialogs(), what='the replace question')
        assert 'Replace mine.yaml?' in h.dialog_labels()
        h.click(h.dialog_button('Cancel'))
        await settle(0.3)
        assert target.read_text(encoding='utf-8') == 'keep me'
        h.click(save)
        await wait_for(lambda: h.open_dialogs(), what='the replace question again')
        h.click(h.dialog_button('Replace'))
        await wait_for(lambda: target.read_text(encoding='utf-8') != 'keep me', what='the replaced file')
        await wait_for(lambda: save.enabled, what='the buttons to come back')
    env(scenario)


@pytest.mark.parametrize('bad', ['-job', '.job', 'prn', 'COM1.yaml'])
def test_b12_bad_job_name_writes_nothing_on_the_recommend_tab(env, bad):
    async def scenario(h):
        await recommend_ready(h)
        h.field('Job name', ui.input, 'recommend').set_value(bad)
        h.click(h.button('Save YAML', 'recommend'))
        await settle(0.4)
        assert sorted(p.name for p in (env.tmp / 'export').glob('*')) == [], 'a file was written'
        assert any('Job name' in m for m in h.notices())
    env(scenario)


def test_b16_double_click_open_trainer_starts_once_on_the_recommend_tab(env):
    with_trainer(env, env.tmp)
    gate = Gate('started')
    env.monkeypatch.setattr(bridge, 'open_webui', gate)
    env.monkeypatch.setattr(common, 'WEBUI_COOLDOWN_S', 0.2)

    async def scenario(h):
        button = h.button('Open RulZ AI Trainer', 'recommend')
        h.click(button)
        await settle(0.15)
        h.click(button)
        await settle(0.15)
        assert len(gate.calls) == 1
        gate.event.set()
        await wait_for(lambda: button.enabled, what='the button to come back')
        assert len(gate.calls) == 1
    env(scenario)


# ---------------------------------------------------------------------------------------------------------------------
# Ask AI tab and Settings tab
# ---------------------------------------------------------------------------------------------------------------------

def test_p3_the_context_preview_is_built_only_while_it_is_open(env):
    count = []
    original = advisor.build_context

    def counting(*args, **kwargs):
        count.append(1)
        return original(*args, **kwargs)

    env.monkeypatch.setattr(advisor, 'build_context', counting)

    async def scenario(h):
        count.clear()
        question = h.field('Your question', ui.textarea, 'advisor')
        for text in ('w', 'wh', 'why'):
            question.set_value(text)
        await settle(0.1)
        assert count == [], f'the preview was built {len(count)} times while closed'
        expansion = h.els(ui.expansion, lambda e: e.props.get('label') == 'Context that will be sent', 'advisor')[0]
        expansion.set_value(True)
        await settle(0.1)
        assert len(count) == 1
        preview = h.els(ui.label, lambda e: 'rz-pre' in e.classes, 'advisor')
        assert any('why' in e.text for e in preview)
        question.set_value('why not')
        await settle(0.1)
        assert len(count) == 2
    env(scenario)


def test_b18_none_as_the_default_helper_starts_ask_ai_without_a_provider(env):
    settings.get().advisor = 'none'
    calls = []
    env.monkeypatch.setattr(advisor, 'ask', lambda *a: calls.append(a) or advisor.AdvisorResult('claude', True, 'ok', [], 0.1))

    async def scenario(h):
        provider = h.field('Provider', ui.select, 'advisor')
        assert provider.value is None
        h.field('Your question', ui.textarea, 'advisor').set_value('why?')
        h.click(h.button('Ask', 'advisor'))
        await settle(0.3)
        assert calls == []
        assert 'Choose a provider.' in h.notices()
    env(scenario)


def test_b18_a_chosen_provider_still_asks(env):
    settings.get().advisor = 'codex'
    calls = []
    env.monkeypatch.setattr(advisor, 'ask', lambda *a: calls.append(a) or advisor.AdvisorResult('codex', True, 'ok', [], 0.1))

    async def scenario(h):
        assert h.field('Provider', ui.select, 'advisor').value == 'codex'
        h.field('Your question', ui.textarea, 'advisor').set_value('why?')
        h.click(h.button('Ask', 'advisor'))
        await wait_for(lambda: calls, what='the question to be sent')
    env(scenario)


def test_b18_a_settings_file_that_cannot_be_written_is_said_plainly(env):
    env.monkeypatch.setattr(settings, 'save', lambda: False)

    async def scenario(h):
        h.click(h.button('Save settings', 'settings'))
        await settle(0.2)
        notes = h.notices()
        assert any('damaged' in m and 'not saved' in m for m in notes), notes
        assert 'Settings saved.' not in notes
    env(scenario)


def test_b18_a_protected_settings_file_shows_a_warning_at_the_top(env):
    env.monkeypatch.setattr(settings, 'is_protected', lambda: True)

    async def scenario(h):
        assert any('damaged' in t for t in h.labels('settings'))
    env(scenario)


def test_b15_reload_knowledge_runs_off_the_event_loop(env):
    threads = []
    original = common.get_knowledge

    def spy(reload=False):
        if reload:
            threads.append(threading.get_ident())
        return original(reload)

    env.monkeypatch.setattr(common, 'get_knowledge', spy)

    async def scenario(h):
        h.click(h.button('Reload knowledge', 'settings'))
        await wait_for(lambda: threads, what='the reload')
        assert threads[0] != h.loop_thread, 'the knowledge was loaded on the event loop thread'
    env(scenario)


# ---------------------------------------------------------------------------------------------------------------------
# Review round: R3 export is for the run it was started on, R4 scan hides the old export card, R1 outside changes
# ---------------------------------------------------------------------------------------------------------------------

def test_r3_an_export_that_waits_is_not_written_for_another_run(env):
    tmp = env.tmp
    base = tmp / 'runs'
    base.mkdir()
    for name in ('runA', 'runB'):
        make_run(base, name)
    export_dir = tmp / 'export'
    queued = []
    with_trainer(env, tmp)
    env.monkeypatch.setattr(bridge, 'queue_local', lambda *a: queued.append(a) or (True, 'queued'))
    gate = threading.Event()
    waiting = []
    real_export_dir = common.export_dir

    def slow_export_dir():  # the export is held at its first await (resolving the folder)
        if not gate.is_set():
            waiting.append(1)
            gate.wait(8)
        return real_export_dir()

    async def scenario(h):
        await open_run_and_propose(h, base)
        h.field('Job name', ui.input, 'runs').set_value('runA_next')
        env.monkeypatch.setattr(common, 'export_dir', slow_export_dir)
        h.click(runs_buttons(h)['Queue locally'])
        await wait_for(lambda: waiting, what='the export to wait')
        select = h.field('Run', ui.select, 'runs')
        select.set_value(str(base / 'runB'))  # another run is picked while the export waits
        await wait_for(lambda: 'runB' in h.labels('runs'), what='run B')
        gate.set()
        await settle(0.6)
        assert sorted(p.name for p in export_dir.glob('*')) == [], 'the old run export was written after a new pick'
        assert not queued, 'the old run export was queued'
    env(scenario)


def test_r4_the_old_export_card_is_hidden_while_a_new_scan_runs(env):
    gate = threading.Event()
    original = dataset_scan.scan
    started = []

    def slow_scan(*args):
        started.append(1)
        if len(started) > 1:
            gate.wait(8)
        return original(*args)

    env.monkeypatch.setattr(dataset_scan, 'scan', slow_scan)

    async def scenario(h):
        await recommend_ready(h)
        save = h.button('Save YAML', 'recommend')
        assert shown(save) and h.state.rec is not None
        h.click(h.button('Scan folders', 'recommend'))
        await wait_for(lambda: len(started) > 1, what='the second scan to start')
        await settle(0.2)
        assert h.state.rec is None, 'the old recommendation stays during the scan'
        assert not shown(save), 'the old Export card can still be used during the scan'
        gate.set()
        await wait_for(lambda: h.button('Scan folders', 'recommend').enabled, what='the scan to end')
    env(scenario)
