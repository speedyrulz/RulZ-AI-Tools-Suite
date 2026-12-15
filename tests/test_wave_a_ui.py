"""Wave A in the UI: caption issues after a scan, the time and cost lines in Export, Copy to ComfyUI, and the
"Where the knowledge is thin" section.

The pages are driven through NiceGUI's user simulation as in test_audit_2026_12_ui.py (no browser, no trainer, no GPU).
"""
import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from nicegui import ui
from PIL import Image

from rulz_optimizer import bridge, estimate as estimate_mod
from rulz_optimizer.ui import common
from test_audit_2026_12_ui import (env, find_runs, make_run, recommend_ready, settle,  # noqa: F401 (env is a fixture)
                                   shown, wait_for, with_trainer)


# ---------------------------------------------------------------------------------------------------------------------
# Caption issues
# ---------------------------------------------------------------------------------------------------------------------

def make_captioned(base: Path, name: str, captions: list[str]) -> Path:
    folder = base / name
    folder.mkdir()
    for i, text in enumerate(captions):
        Image.new('RGB', (32, 40), 'red').save(folder / f'img{i}.png')
        (folder / f'img{i}.txt').write_text(text, encoding='utf-8')
    return folder


async def scan(h, folder: Path):
    h.field('Dataset folders', ui.textarea, 'recommend').set_value(str(folder))
    h.click(h.button('Scan folders', 'recommend'))
    await wait_for(lambda: h.state.scan is not None, what='the scan')


def test_caption_issues_show_after_a_scan_and_follow_the_trigger(env):
    async def scenario(h):
        folder = make_captioned(h.tmp, 'zoe', ['a photo of a dog sitting here', 'a dog on the grass outside'])
        await scan(h, folder)
        issue = "2 captions do not contain the trigger word 'zoe'."
        await wait_for(lambda: issue in h.labels('recommend'), what='the caption issue')
        assert any(e.props.get('label') == 'Show files' for e in h.els(ui.expansion, None, 'recommend'))
        names = h.labels('recommend')
        assert 'img0.png' in names and 'img1.png' in names, 'file names only are listed'
        assert not any(str(folder) in text for text in names if text != str(folder) and text.endswith('.png'))
        # a trigger that the captions do contain: the issue goes
        h.field('Trigger word', ui.input, 'recommend').set_value('dog')
        await wait_for(lambda: not any('do not contain the trigger word' in t for t in h.labels('recommend')),
                       what='the issue to go')
    env(scenario)


def test_no_caption_issues_shows_nothing_extra(env):
    async def scenario(h):
        folder = make_captioned(h.tmp, 'zoe', ['zoe sitting on a bench in the park', 'zoe walking along the beach'])
        await scan(h, folder)
        await settle(0.4)
        assert not any(e.props.get('label') == 'Show files' for e in h.els(ui.expansion, None, 'recommend'))
        assert not any('trigger word' in t and 'not contain' in t for t in h.labels('recommend'))
    env(scenario)


def test_caption_files_are_capped_at_fifty(env):
    async def scenario(h):
        folder = make_captioned(h.tmp, 'zoe', ['dog'] * 53)  # all too short and without the trigger
        await scan(h, folder)
        await wait_for(lambda: 'and 3 more' in h.labels('recommend'), what='the "and 3 more" line')
        listed = [t for t in h.labels('recommend') if t.startswith('img') and t.endswith('.png')]
        assert len(listed) == 100  # 50 per issue, two issues (no trigger, too short)
    env(scenario)


# ---------------------------------------------------------------------------------------------------------------------
# Time and cost lines
# ---------------------------------------------------------------------------------------------------------------------

def estimate_lines(h):
    return [t for t in h.labels('recommend') if t.startswith(('No estimate', 'about ')) or ' of training' in t]


def test_estimate_says_no_estimate_yet_without_runs(env):
    async def scenario(h):
        await recommend_ready(h)
        await wait_for(lambda: len([t for t in h.labels('recommend') if t.startswith('No estimate yet')]) == 2,
                       what='both estimate lines')
    env(scenario)


def test_estimate_lines_come_from_earlier_runs(env):
    seen = {}

    def fake_speeds(roots):
        seen['roots'] = list(roots)
        return [estimate_mod.RunSpeed(Path('x'), seen['arch'], 2.0, None, None, False),
                estimate_mod.RunSpeed(Path('y'), seen['arch'], 1.0, None, None, True)]

    env.monkeypatch.setattr(estimate_mod, 'run_speeds', fake_speeds)
    env.monkeypatch.setattr(bridge, 'fleet_instances', lambda: [
        {'id': 1, 'label': 'a', 'gpu': 'RTX', 'status': 'running', 'gone': False, 'enabled': True, 'dph': 0.5}])

    async def scenario(h):
        seen['arch'] = h.state.model_id
        await recommend_ready(h)
        await wait_for(lambda: len([t for t in h.labels('recommend') if ' of training' in t]) == 2,
                       what='both estimate lines')
        lines = [t for t in h.labels('recommend') if ' of training' in t]
        assert any('about $' in t for t in lines), 'the vast.ai line has a cost'
        assert any('$' not in t for t in lines), 'the local line has none'
        assert all('from 1 earlier run' in t for t in lines)
        assert seen['roots'] == common.run_roots()
    env(scenario)


def test_a_slow_old_estimate_does_not_overwrite_a_newer_one(env):
    calls = []

    def slow_then_fast(roots):
        calls.append(1)
        if len(calls) == 1:
            import time
            time.sleep(0.8)
        return []

    env.monkeypatch.setattr(estimate_mod, 'run_speeds', slow_then_fast)

    async def scenario(h):
        await recommend_ready(h)  # first request, slow
        h.click(h.button('Recommend settings', 'recommend'))
        await wait_for(lambda: len(calls) == 2, what='the second estimate request')
        await wait_for(lambda: len([t for t in h.labels('recommend') if t.startswith('No estimate yet')]) == 2,
                       what='the newer result')
        await asyncio.sleep(1.0)  # the older one finishes now and must not change anything
        assert len([t for t in h.labels('recommend') if t.startswith('No estimate yet')]) == 2
        assert not any(t.startswith('Estimating') for t in h.labels('recommend'))
    env(scenario)


# ---------------------------------------------------------------------------------------------------------------------
# Copy to ComfyUI
# ---------------------------------------------------------------------------------------------------------------------

async def open_run_with_checkpoint(h, name='runA'):
    base = h.tmp / 'runs'
    base.mkdir()
    path = make_run(base, name)
    (path / f'{name}_100.safetensors').write_bytes(b'weights')
    select = await find_runs(h, base)
    select.set_value(str(path))
    await wait_for(lambda: 'Best checkpoints' in h.labels('runs'), what='the run page')
    return path


def copy_buttons(h):
    return h.els(ui.button, lambda e: e.text == 'Copy to ComfyUI', 'runs')


def test_copy_button_only_next_to_a_checkpoint_file(env):
    async def scenario(h):
        base = h.tmp / 'runs'
        base.mkdir()
        path = make_run(base, 'runA')
        select = await find_runs(h, base)
        select.set_value(str(path))
        await wait_for(lambda: 'Best checkpoints' in h.labels('runs'), what='the run page')
        assert copy_buttons(h) == [], 'no checkpoint file, no button'
    env(scenario)


def test_copy_needs_a_trainer_folder(env):
    calls = []
    env.monkeypatch.setattr(bridge, 'comfy_target', lambda *a: calls.append(a))

    async def scenario(h):
        await open_run_with_checkpoint(h)
        buttons = copy_buttons(h)
        assert len(buttons) == 3  # face, body, combined
        h.click(buttons[0])
        await settle(0.3)
        assert 'Set the RulZ AI Trainer folder under Settings first.' in [m for m in h.notices()]
        assert calls == []
    env(scenario)


def test_copy_new_file(env):
    calls = []

    def target(inst, src, arch, filename):
        calls.append(('target', Path(src).name, arch, filename))
        return {'ok': True, 'state': 'new', 'target': '/c/loras/krea2/x.safetensors', 'folder': '/c/loras/krea2',
                'found_by': 'launcher', 'note': 'Made the folder.'}

    def copy(inst, src, tgt, how):
        calls.append(('copy', tgt, how))
        return {'ok': True, 'result': 'copied', 'target': tgt}

    env.monkeypatch.setattr(bridge, 'comfy_target', target)
    env.monkeypatch.setattr(bridge, 'comfy_copy', copy)

    async def scenario(h):
        with_trainer(env, h.tmp)
        await open_run_with_checkpoint(h)
        h.click(copy_buttons(h)[0])
        await wait_for(lambda: len(calls) == 2, what='the copy')
        await settle(0.2)
        assert calls[0][1:3] == ('runA_100.safetensors', 'krea2')
        assert calls[0][3] == bridge.comfy_name('runA', 100, 'face')
        assert calls[1] == ('copy', '/c/loras/krea2/x.safetensors', 'new')
        text = ' '.join(m for m in h.notices())
        assert 'Copied to /c/loras/krea2/x.safetensors' in text and 'Made the folder.' in text
        assert 'Found through the RulZ ComfyUI Launcher' in text
        assert all(b.enabled for b in copy_buttons(h)), 'the button comes back'
    env(scenario)


def test_copy_same_file_only_says_so(env):
    calls = []
    env.monkeypatch.setattr(bridge, 'comfy_target', lambda *a: {
        'ok': True, 'state': 'same', 'target': '/c/x.safetensors', 'folder': '/c', 'found_by': 'trainer', 'note': ''})
    env.monkeypatch.setattr(bridge, 'comfy_copy', lambda *a: calls.append(a))

    async def scenario(h):
        with_trainer(env, h.tmp)
        await open_run_with_checkpoint(h)
        h.click(copy_buttons(h)[0])
        await wait_for(lambda: any('Already in ComfyUI' in m for m in h.notices()), what='the notice')
        assert 'Already in ComfyUI: /c/x.safetensors' in [m for m in h.notices()]
        assert calls == []
    env(scenario)


@pytest.mark.parametrize('button, how', [('Keep both', 'keep_both'), ('Replace', 'replace'), ('Cancel', None)])
def test_copy_other_file_asks_first(env, button, how):
    calls = []
    env.monkeypatch.setattr(bridge, 'comfy_target', lambda *a: {
        'ok': True, 'state': 'differs', 'target': '/c/loras/x.safetensors', 'folder': '/c/loras',
        'found_by': 'trainer', 'note': ''})
    env.monkeypatch.setattr(bridge, 'comfy_copy', lambda inst, src, tgt, h_: calls.append(h_) or
                            {'ok': True, 'result': 'copied', 'target': '/c/loras/x_2.safetensors'})

    async def scenario(h):
        with_trainer(env, h.tmp)
        await open_run_with_checkpoint(h)
        h.click(copy_buttons(h)[0])
        await wait_for(lambda: h.open_dialogs(), what='the dialog')
        assert 'A different file named x.safetensors is already in /c/loras.' in h.dialog_labels()
        assert calls == []
        h.click(h.dialog_button(button))
        await settle(0.4)
        assert calls == ([how] if how else [])
        if how:
            assert any('Copied to /c/loras/x_2.safetensors' in m for m in h.notices())
    env(scenario)


def test_copy_not_ok_shows_the_message(env):
    calls = []
    env.monkeypatch.setattr(bridge, 'comfy_target',
                            lambda *a: {'ok': False, 'message': 'No ComfyUI folder found.'})
    env.monkeypatch.setattr(bridge, 'comfy_copy', lambda *a: calls.append(a))

    async def scenario(h):
        with_trainer(env, h.tmp)
        await open_run_with_checkpoint(h)
        h.click(copy_buttons(h)[0])
        await wait_for(lambda: 'No ComfyUI folder found.' in [m for m in h.notices()], what='the message')
        assert calls == []
        assert all(b.enabled for b in copy_buttons(h))
    env(scenario)


# ---------------------------------------------------------------------------------------------------------------------
# Knowledge tab
# ---------------------------------------------------------------------------------------------------------------------

def test_knowledge_tab_shows_where_the_knowledge_is_thin(env):
    async def scenario(h):
        h.state.goto('knowledge')  # built when it is first opened
        labels = h.labels('knowledge')
        assert 'Where the knowledge is thin' in labels
        assert 'All models' in labels
        chips = [t for t in labels if t.split(' ')[0] in ('Guess', 'Reported', 'Disputed') and t.split(' ')[-1].isdigit()]
        assert {'Guess', 'Reported', 'Disputed'} <= {t.split(' ')[0] for t in chips}
        assert any(t.startswith('Old sources ') for t in labels) and any(t.startswith('Open questions ') for t in labels)
        heads = [e.text for e in h.els(ui.label, None, 'knowledge') if e.text in ('Model', 'Guess', 'Reported',
                                                                                    'Disputed', 'Measured',
                                                                                    'Newest source')]
        assert len(heads) >= 6
        # the section comes before the dataset rules
        order = [e.text for e in h.els(ui.label, None, 'knowledge')]
        if 'Dataset rules' in order:
            assert order.index('Where the knowledge is thin') < order.index('Dataset rules')
        # picking another model changes the lines
        model = h.field('Model', ui.select, 'knowledge')
        other = next(k for k in model.options if k != model.value)
        model.set_value(other)
        await settle(0.3)
        assert 'Where the knowledge is thin' in h.labels('knowledge')
    env(scenario)
