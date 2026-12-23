"""Audit 2026-12, second round: the Runs tab, what the Ask AI tab sends and the Settings tab (findings ui-runs-1..11)."""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import yaml
from nicegui import ui
from PIL import Image

from rulz_optimizer import advisor, bridge, diagnose, runs, settings
from rulz_optimizer.ui import common, runs_page
from test_audit_2026_12_ui import (Gate, env, find_runs, make_run, open_run_and_propose, recommend_ready,  # noqa: F401
                                   runs_buttons, settle, wait_for, with_trainer)


def runs_base(env, *names):
    base = env.tmp / 'runs'
    base.mkdir()
    for name in names:
        make_run(base, name)
    return base


def write_run(base, name, rows=(), status=None, files=(), probes=(), samples=(), **config):
    """A run folder: likeness rows, status.json, empty checkpoint files and small images."""
    path = Path(base) / name
    path.mkdir(parents=True)
    (path / 'config.yaml').write_text(yaml.safe_dump({'job_name': name, 'model_arch': 'krea2', **config}), encoding='utf-8')
    (path / 'likeness.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')
    (path / 'status.json').write_text(json.dumps(status or {'done': True}), encoding='utf-8')
    for file in files:
        (path / file).write_bytes(b'lora')
    for folder, images in (('probes', probes), ('samples', samples)):
        (path / folder).mkdir()
        for image in images:
            Image.new('RGB', (8, 8)).save(path / folder / image)
    return path


def row(step, combined, racer=None):
    out = {'step': step, 'combined_norm_ema': combined, 'face_norm': combined, 'body_norm': combined}
    return out if racer is None else {**out, 'racer': racer}


async def open_page(h, base, name):
    select = await find_runs(h, base)
    select.set_value(str(base / name))
    await wait_for(lambda: 'What the numbers show' in h.labels('runs'), what='the run page')
    return select


# ---------------------------------------------------------------------------------------------------------------------
# ui-runs-1: the model the Ask AI tab is about
# ---------------------------------------------------------------------------------------------------------------------

def sent_model(env):
    """The model ids build_context is called with, newest last."""
    seen = []
    original = advisor.build_context
    env.monkeypatch.setattr(advisor, 'build_context', lambda k, mid, **kw: seen.append(mid) or original(k, mid, **kw))
    return seen


def test_ask_ai_about_a_run_is_about_the_runs_model(env):
    base = runs_base(env, 'runA')  # a krea2 run
    seen = sent_model(env)

    async def scenario(h):
        model = h.field('Model', ui.select, 'recommend')
        model.set_value(next(k for k in model.options if k != 'krea2'))
        h.els(ui.expansion, lambda e: e.text == 'Context that will be sent')[0].set_value(True)
        await open_run_and_propose(h, base)
        h.click(h.button('Ask an AI why this happened', 'runs'))
        await settle(0.1)
        assert seen[-1] == 'krea2'
        # without the run in the context the Recommend tab's model counts again
        h.els(ui.checkbox, lambda e: e.text == 'Include the run analysis', 'advisor')[0].set_value(False)
        assert seen[-1] == h.state.model_id != 'krea2'
    env(scenario)


def test_ask_ai_about_a_newer_recommendation_is_not_about_the_open_run(env):
    base = runs_base(env, 'runA')
    seen = sent_model(env)

    async def scenario(h):
        await open_page(h, base, 'runA')
        model = h.field('Model', ui.select, 'recommend')
        model.set_value(next(k for k in model.options if k != 'krea2'))
        h.els(ui.expansion, lambda e: e.text == 'Context that will be sent')[0].set_value(True)
        await recommend_ready(h)
        h.click(h.button('Ask an AI about this', 'recommend'))
        await settle(0.1)
        assert seen[-1] == h.state.model_id != 'krea2'
    env(scenario)


# ---------------------------------------------------------------------------------------------------------------------
# ui-runs-2: whose checkpoint a race's best point names
# ---------------------------------------------------------------------------------------------------------------------

def race_files(tmp_path, last, files):
    rows = [row(400, 40, 'A'), row(400, 50, 'B'), row(800, 45, 'A'), row(800, 80, 'B'), row(900, 46), row(1000, 47)]
    status = {'done': True, 'race': {'winner': 'B', 'last': last, 'names': ['A', 'B'], 'best_step': {'A': 800, 'B': 800}}}
    return write_run(tmp_path, 'rr', rows, status, files)


def test_a_races_best_checkpoint_is_never_another_rows_file(env):
    base = env.tmp / 'runs'
    race_files(base, 'A', ['rr_000800.safetensors', 'rr_001000.safetensors'])  # A trained on under the run's own names

    async def scenario(h):
        await open_page(h, base, 'rr')
        assert any(t.startswith('Best combined: step 800') for t in h.labels('runs'))
        assert not any('rr_000800' in t for t in h.labels('runs')), "row A's file named as row B's best"
        assert not h.els(ui.button, lambda e: e.text.startswith('Copy to ComfyUI'), 'runs')
    env(scenario)


def test_a_races_best_checkpoint_is_the_winning_rows_own_file(env):
    base = env.tmp / 'runs'
    race_files(base, 'A', ['rr_000800.safetensors', 'rr_A_000800.safetensors', 'rr_B_000800.safetensors'])

    async def scenario(h):
        await open_page(h, base, 'rr')
        best = [t for t in h.labels('runs') if t.startswith('Best combined')]
        assert len(best) == 1 and 'rr_B_000800.safetensors' in best[0]
    env(scenario)


# ---------------------------------------------------------------------------------------------------------------------
# ui-runs-3: the result of a copy reaches the user after another run was opened
# ---------------------------------------------------------------------------------------------------------------------

def copy_then_switch(env, monkey, result_text):
    base = env.tmp / 'runs'
    write_run(base, 'runA', [row(100, 50)], files=['runA_000100.safetensors'])
    make_run(base, 'runB')
    with_trainer(env, env.tmp)
    gate = Gate()
    env.monkeypatch.setattr(bridge, 'comfy_target', lambda *a: {'ok': True, 'state': 'new', 'target': str(env.tmp / 'x.safetensors')})
    env.monkeypatch.setattr(bridge, 'comfy_copy', lambda *a: gate(*a) or monkey())

    async def scenario(h):
        select = await open_page(h, base, 'runA')
        h.click(h.els(ui.button, lambda e: e.text == 'Copy to ComfyUI', 'runs')[0])
        await wait_for(lambda: gate.calls, what='the copy')
        select.set_value(str(base / 'runB'))
        await wait_for(lambda: h.state.run is not None and h.state.run.job == 'runB', what='run B')
        gate.event.set()
        await wait_for(lambda: any(result_text in n for n in h.notices()), timeout=3, what='the notice')
    env(scenario)


def test_a_failed_copy_is_reported_after_another_run_was_opened(env):
    copy_then_switch(env, lambda: {'ok': False, 'message': 'DISK FULL'}, 'DISK FULL')


def test_a_copy_that_raises_is_reported_after_another_run_was_opened(env):
    def boom():
        raise OSError('share gone')
    copy_then_switch(env, boom, 'share gone')


def test_the_same_name_question_still_opens_after_another_run_was_opened(env):
    base = env.tmp / 'runs'
    write_run(base, 'runA', [row(100, 50)], files=['runA_000100.safetensors'])
    make_run(base, 'runB')
    with_trainer(env, env.tmp)
    gate, copied = Gate({'ok': True, 'state': 'differs', 'target': str(env.tmp / 'x.safetensors')}), []
    env.monkeypatch.setattr(bridge, 'comfy_target', gate)
    env.monkeypatch.setattr(bridge, 'comfy_copy', lambda *a: copied.append(a) or {'ok': True, 'target': 'x'})

    async def scenario(h):
        select = await open_page(h, base, 'runA')
        h.click(h.els(ui.button, lambda e: e.text == 'Copy to ComfyUI', 'runs')[0])
        await wait_for(lambda: gate.calls, what='the look at the target')
        select.set_value(str(base / 'runB'))
        await wait_for(lambda: h.state.run is not None and h.state.run.job == 'runB', what='run B')
        gate.event.set()
        await wait_for(lambda: h.open_dialogs(), timeout=3, what='the question')
        h.click(h.dialog_button('Keep both'))
        await wait_for(lambda: copied and h.notices(), what='the copy and its notice')
        assert copied[0][3] == 'keep_both'
    env(scenario)


# ---------------------------------------------------------------------------------------------------------------------
# ui-runs-4 and ui-runs-8: the dataset folders of "Queue on vast.ai"
# ---------------------------------------------------------------------------------------------------------------------

def queue_vast(env, datasets, check):
    """Queue a run with these dataset paths on vast.ai, then check(the pushed folder lists, the labels)."""
    base = env.tmp / 'runs'
    write_run(base, 'runA', [row(100, 50), row(1000, 30)], datasets=[{'path': str(p)} for p in datasets])
    calls = []
    env.monkeypatch.setattr(bridge, 'queue_vast', lambda inst, path, job, folders, *a: calls.append(list(folders)) or (True, 'Queued.'))

    async def scenario(h):
        await open_run_and_propose(h, base)
        button = runs_buttons(h)['Queue on vast.ai']
        before = set(h.labels('runs'))
        h.click(button)
        await wait_for(lambda: button.enabled and set(h.labels('runs')) - before, what='the result')
        check(calls, ' '.join(set(h.labels('runs')) - before))
    env(scenario)


def test_queue_on_vast_refuses_and_names_a_missing_dataset_folder(env):
    with_trainer(env, env.tmp)
    here, gone = env.tmp / 'here', env.tmp / 'gone_folder'
    here.mkdir()

    def check(calls, text):
        assert calls == [], 'queued without one of its datasets'
        assert 'gone_folder' in text
    queue_vast(env, [here, gone], check)


def test_queue_on_vast_finds_relative_folders_in_the_trainers_folder(env):
    trainer = with_trainer(env, env.tmp)
    folder = trainer.root / 'datasets' / 'me'
    folder.mkdir(parents=True)

    def check(calls, text):
        assert calls == [[folder]] and calls[0][0].is_absolute()
    queue_vast(env, ['datasets/me'], check)


# ---------------------------------------------------------------------------------------------------------------------
# ui-runs-5: a run folder that is gone
# ---------------------------------------------------------------------------------------------------------------------

def test_a_deleted_run_folder_is_not_a_run_without_warnings(env):
    base = env.tmp / 'runs'
    path = write_run(base, 'live', [row(100, 50)], status={'done': False, 'step': 100})

    async def scenario(h):
        select = await open_page(h, base, 'live')
        assert 'No warning signs so far.' in h.labels('runs')
        shutil.rmtree(path)
        await h.state.live_check.tick()
        assert 'No warning signs so far.' not in h.labels('runs')
        assert any('Could not re-read the run' in t for t in h.labels('runs'))
        # the folder comes back (a share that dropped): the next look is a normal one again
        write_run(base, 'live', [row(100, 50)], status={'done': False, 'step': 100})
        await h.state.live_check.tick()
        assert 'No warning signs so far.' in h.labels('runs')
        # picking the deleted run from the old list
        shutil.rmtree(path)
        select.set_value(None)
        select.set_value(str(path))
        await wait_for(lambda: any('Could not read this run' in t for t in h.labels('runs')), timeout=3, what='the error')
        assert h.state.run is None and 'Live check' not in h.labels('runs')
    env(scenario)


# ---------------------------------------------------------------------------------------------------------------------
# ui-runs-6: samples without a step
# ---------------------------------------------------------------------------------------------------------------------

def sample_hint(env, samples):
    base = env.tmp / 'runs'
    write_run(base, 'runA', [row(100, 50)], samples=samples)
    found = []

    async def scenario(h):
        await open_page(h, base, 'runA')
        found.extend(t for t in h.labels('runs') if t.startswith('The best checkpoint is step 100'))
    env(scenario)
    assert len(found) == 1
    return found[0]


def test_the_nearest_sample_step_is_a_real_one(env):
    hint = sample_hint(env, ['mine.png', 'step000250_0.png'])
    assert '250' in hint and '-1' not in hint


def test_no_nearest_sample_step_when_no_sample_has_one(env):
    assert '-1' not in sample_hint(env, ['mine.png'])


# ---------------------------------------------------------------------------------------------------------------------
# ui-runs-7: the winner's images after a race
# ---------------------------------------------------------------------------------------------------------------------

def race_images(tmp_path, winner):
    rows = [row(400, 50, 'A'), row(400, 40, 'B'), row(800, 60)]
    return runs.load_run(write_run(
        tmp_path, 'rr', rows, {'done': True, 'race': {'winner': winner, 'last': 'A', 'names': ['A', 'B']}},
        probes=['A_step000400_face_0.png', 'B_step000400_face_0.png', 'step000800_face_0.png']))


def names_of(groups):
    return {step: [p.name for p in images] for step, images in groups.items()}


def test_the_winners_images_after_the_race_are_offered_to_the_ai(tmp_path):
    assert names_of(runs_page.image_groups(race_images(tmp_path, 'A'))) == {
        400: ['A_step000400_face_0.png'], 800: ['step000800_face_0.png']}


def test_another_rows_images_after_the_race_are_not_offered_as_the_winners(tmp_path):
    assert names_of(runs_page.image_groups(race_images(tmp_path, 'B'))) == {400: ['B_step000400_face_0.png']}


# ---------------------------------------------------------------------------------------------------------------------
# ui-runs-9: proposals that arrive after another run was opened
# ---------------------------------------------------------------------------------------------------------------------

def test_late_proposals_are_not_the_next_runs(env):
    base = runs_base(env, 'runA', 'runB')
    original, gate = diagnose.propose, Gate()
    env.monkeypatch.setattr(diagnose, 'propose', lambda *a: gate(*a) or original(*a))

    async def scenario(h):
        select = await open_page(h, base, 'runA')
        h.click(h.button('Propose fixes', 'runs'))
        await wait_for(lambda: gate.calls, what='the proposals')
        select.set_value(str(base / 'runB'))
        await wait_for(lambda: h.state.run is not None and h.state.run.job == 'runB', what='run B')
        gate.event.set()
        await settle(0.4)
        assert h.state.proposals == [], "run A's proposals under run B"
        h.click(h.button('Propose fixes', 'runs'))
        await wait_for(lambda: h.state.proposals, what="run B's own proposals")
    env(scenario)


# ---------------------------------------------------------------------------------------------------------------------
# ui-runs-10: saved settings show on the page at once
# ---------------------------------------------------------------------------------------------------------------------

def test_a_saved_export_folder_shows_at_once(env):
    async def scenario(h):
        new = str(h.tmp / 'brand_new_export')
        next(e for e in h.els(ui.input, None, 'settings') if e.value == settings.get().export_dir).set_value(new)
        h.click(h.button('Save settings', 'settings'))
        await settle(0.1)
        assert Path(new) == common.export_dir()
        assert any(new in t for t in h.labels('settings')), 'the page still names the old export folder'
    env(scenario)


def test_a_saved_model_name_reaches_the_ask_ai_tab(env):
    async def scenario(h):
        h.field(f"{advisor.PROVIDER_LABELS['claude']}: model (optional)", ui.input, 'settings').set_value('opus')
        h.click(h.button('Save settings', 'settings'))
        await settle(0.1)
        assert h.field('Model (optional)', ui.input, 'advisor').value == 'opus'
    env(scenario)


def test_saved_settings_keep_what_was_typed_on_the_ask_ai_tab(env):
    async def scenario(h):
        model = h.field('Model (optional)', ui.input, 'advisor')
        model.set_value('my-own')
        h.field(f"{advisor.PROVIDER_LABELS['claude']}: model (optional)", ui.input, 'settings').set_value('opus')
        h.click(h.button('Save settings', 'settings'))
        await settle(0.1)
        assert model.value == 'my-own'
    env(scenario)


# ---------------------------------------------------------------------------------------------------------------------
# ui-runs-11: probe images of a run with several people
# ---------------------------------------------------------------------------------------------------------------------

def test_probe_images_of_several_people_are_shown(env):
    names = ['step000100_anna_body_0.png', 'step000100_anna_check-side_view_0.png', 'step000100_anna_face_0.png',
             'step000100_ben_face_0.png']
    base = env.tmp / 'runs'
    path = write_run(base, 'runA', [row(100, 50)], probes=names)
    run = runs.load_run(path)
    assert sorted(p.name for p in runs.probe_images_of(run)[100]) == names
    assert sorted(p.name for p in runs_page.image_groups(run)[100]) == names

    async def scenario(h):
        await open_page(h, base, 'runA')
        images = {e.props.get('alt') for e in h.els(ui.element, lambda e: e.tag == 'img', 'runs')}
        assert set(names) <= images
    env(scenario)


def test_a_race_rows_name_is_read_from_images_that_name_a_person(tmp_path):
    rows = [{**row(100, 50), 'images': ['probes/my_row_step000100_anna_face_0.png']}]
    run = runs.load_run(write_run(tmp_path, 'rr', rows, probes=['my_row_step000100_anna_face_0.png']))
    assert run.probes[0].racer == 'my_row'
    assert list(runs.probe_images_of(run, 'my_row')) == [100]


# ---------------------------------------------------------------------------------------------------------------------
# review of the fixes
# ---------------------------------------------------------------------------------------------------------------------

def test_a_fine_tunes_main_file_is_the_best_checkpoint(tmp_path):
    path = write_run(tmp_path, 'ft', [row(200, 50)], files=['ft_000200.safetensors', 'ft_000200_r16.safetensors'])
    run = runs.load_run(path)
    assert [c.path.name for c in runs_page._checkpoints_near(run, run.probes[0])] == ['ft_000200.safetensors']


def test_datasets_given_as_plain_paths_are_counted(tmp_path):
    (tmp_path / 'a').mkdir()
    cfg = {'datasets': [{'path': 'a'}, ' gone ', None, 3], 'dataset_dir': 'x'}
    assert runs_page.run_datasets(cfg, tmp_path) == [tmp_path / 'a']
    assert runs_page.missing_datasets(cfg, tmp_path) == [tmp_path / 'gone']


def test_a_new_default_provider_keeps_the_typed_model(env):
    async def scenario(h):
        model = h.field('Model (optional)', ui.input, 'advisor')
        model.set_value('my-own')
        h.field('Default provider', ui.select, 'settings').set_value('codex')
        h.click(h.button('Save settings', 'settings'))
        await settle(0.1)
        assert model.value == 'my-own'
    env(scenario)
