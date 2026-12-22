"""Regression tests for the second 2026-12 audit: the vast.ai queue, the race verdict and the trainer's history."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import yaml
from PIL import Image

from rulz_optimizer import bridge, race
from rulz_optimizer.runs import load_run
from test_audit_2026_12_ui import (env, open_run_and_propose, recommend_ready, runs_buttons,  # noqa: F401 (env: fixture)
                                   settle, wait_for, with_trainer)
from test_history_helper import make_trainer, record, trainer_home, write_history  # noqa: F401 (trainer_home: fixture)
from test_race import _race_run

TRAINER = Path(__file__).resolve().parents[2] / 'RulzTrainer'
FLAG = '--upload-local-files'


# ---------------------------------------------------------------- bridge-1: files outside the dataset folders

def fleet_answers(monkeypatch, path):
    """The fleet tool as far as this app sees it: it refuses to send `path` until the flag is given."""
    calls = []

    def run_capture(args, **kwargs):
        calls.append(list(args))
        if FLAG in args:
            out, err, code = json.dumps({'queued': [{'id': '1', 'job': 'j'}]}), f'Uploading these:\n  {path}', 0
        else:
            out, code = '', 1
            err = ('[refused] This run would upload these from this computer to the instance:\n'
                   f'  {path} (file, 10 B)\n  10 B in all (1 item)\n'
                   f'Add {FLAG} to send them; nothing was queued.')
        return SimpleNamespace(returncode=code, stdout=out, stderr=err, timed_out=False)

    monkeypatch.setattr(bridge._proc, 'run_capture', run_capture)
    return calls


def ui_trainer(env):
    trainer = with_trainer(env, env.tmp)
    script = trainer.root / 'scripts' / 'vast' / 'rulz_fleet.py'
    script.parent.mkdir(parents=True)
    script.write_text('', encoding='utf-8')
    env.monkeypatch.setattr(bridge, 'history_runs', lambda inst: {'ok': False, 'message': 'none'})
    return fleet_answers(env.monkeypatch, 'refs{1}.png')


def vast_run(base):
    """A run whose dataset folder is on this PC."""
    path, data = base / 'runA', base.parent / 'data'
    path.mkdir(parents=True)
    data.mkdir()
    cfg = {'job_name': 'runA', 'model_arch': 'krea2', 'steps': 1000, 'datasets': [{'path': str(data)}]}
    (path / 'config.yaml').write_text(yaml.safe_dump(cfg), encoding='utf-8')
    (path / 'status.json').write_text(json.dumps({'done': True}), encoding='utf-8')
    rows = [{'step': s, 'face_norm': v, 'body_norm': v, 'combined_norm_ema': v}
            for s, v in ((250, 30), (500, 50), (750, 40), (1000, 30))]
    (path / 'likeness.jsonl').write_text('\n'.join(map(json.dumps, rows)), encoding='utf-8')


@pytest.mark.parametrize('answer', ['Send and queue', 'Cancel'])
def test_bridge1_runs_tab_shows_the_files_and_sends_them_only_after_a_yes(env, answer):  # noqa: F811
    vast_run(env.tmp / 'runs')
    calls = ui_trainer(env)

    async def scenario(h):
        await open_run_and_propose(h, env.tmp / 'runs')
        h.click(runs_buttons(h)['Queue on vast.ai'])
        await wait_for(h.open_dialogs, what='the question')
        assert any('refs{1}.png' in t for t in h.dialog_labels())
        assert len(calls) == 1 and FLAG not in calls[0]
        h.click(h.dialog_button(answer))
        if answer == 'Cancel':
            await wait_for(lambda: any('Not queued' in t for t in h.labels('runs')), what='the refusal')
            assert len(calls) == 1 and not any(FLAG in t for t in h.labels('runs'))
        else:
            await wait_for(lambda: any('Queued on vast.ai: j.' in t for t in h.labels('runs')), what='the result')
            assert len(calls) == 2 and [a for a in calls[1] if a != FLAG] == calls[0]
    env(scenario)


@pytest.mark.parametrize('page_changes', [False, True])
def test_bridge1_recommend_tab_queues_after_a_yes_unless_the_page_changed(env, page_changes):  # noqa: F811
    calls = ui_trainer(env)

    async def scenario(h):
        await recommend_ready(h)
        h.click(h.button('Queue on vast.ai', 'recommend'))
        await wait_for(h.open_dialogs, what='the question')
        assert any('refs{1}.png' in t for t in h.dialog_labels())
        if page_changes:
            h.state.rec = None
        h.click(h.dialog_button('Send and queue'))
        if page_changes:
            await settle(0.3)
            assert len(calls) == 1
        else:
            await wait_for(lambda: any('Queued on vast.ai: j.' in t for t in h.labels('recommend')), what='the result')
            assert len(calls) == 2 and FLAG in calls[1]
    env(scenario)


def test_bridge1_with_the_real_fleet_tool(tmp_path, monkeypatch):
    """Its own refusal is understood, and the second call queues (a private fleet folder with no instance)."""
    monkeypatch.setenv('RULZ_VAST_HOME', str(tmp_path / 'vast'))
    monkeypatch.setenv('RULZ_TRAINER_HOME', str(tmp_path / 'home'))
    monkeypatch.setenv('PYTHONDONTWRITEBYTECODE', '1')
    data, face = tmp_path / 'data', tmp_path / 'refs' / 'face {1}.png'
    for image in (data / 'a.png', face):
        image.parent.mkdir()
        Image.new('RGB', (64, 64), 'red').save(image)
    cfg = tmp_path / 'c.yaml'
    cfg.write_text(yaml.safe_dump({'job_name': 'j', 'model_arch': 'krea2', 'steps': 100, 'face_refs': [str(face)],
                                   'datasets': [{'path': str(data)}]}), encoding='utf-8')
    inst = bridge.TrainerInstall(TRAINER, Path(sys.executable), None)
    ok, text = bridge.queue_vast(inst, cfg, 'j', [data])
    assert not ok and face.name in bridge.needs_upload_ok(text)
    ok, text = bridge.queue_vast(inst, cfg, 'j', [data], True)
    assert ok and text.startswith('Queued on vast.ai: j.'), text


def test_bridge1_other_answers_ask_nothing():
    for text in ('', '[refused] No such config', f'usage: rulz_fleet.py [{FLAG}]'):
        assert bridge.needs_upload_ok(text) is None


# ---------------------------------------------------------------- bridge-2 to bridge-4: the race verdict

def verdict_of(tmp_path, scores, names=('current', 'side'), state=None, done=True):
    _race_run(tmp_path, scores, names=names)
    (tmp_path / 'status.json').write_text(json.dumps({'done': done, 'race': state or {}}), encoding='utf-8')
    verdict = race.race_verdict(load_run(tmp_path))
    return verdict, {r.name: r for r in verdict.racers}


def test_bridge2_a_race_stopped_mid_round_compares_the_steps_every_row_reached(tmp_path):
    _, rows = verdict_of(tmp_path, {'current': [(500, 30), (1000, 50), (1500, 70)], 'side': [(500, 30), (1000, 50)]})
    assert rows['side'].verdict == race.CLOSE and rows['side'].gap == 0


@pytest.mark.parametrize('done', [True, False])
def test_bridge3_a_reference_that_left_is_no_baseline(tmp_path, done):
    curve = [(1000, 50), (1500, 60), (2000, 70)]
    verdict, rows = verdict_of(tmp_path, {'current': curve[:1], 'side': curve, 'twin': curve},
                               ('current', 'side', 'twin'), {'dropped': {'current': 2}}, done)
    assert rows['current'].verdict == race.LEFT
    for name in ('side', 'twin'):
        assert rows[name].gap is None and rows[name].verdict not in (race.AHEAD, race.BEHIND, race.CLOSE)
    assert not verdict.ruler_from_twin


def test_bridge3_a_twin_that_left_is_no_ruler(tmp_path):
    curve = [(1000, 50), (1500, 60), (2000, 70)]
    verdict, rows = verdict_of(tmp_path, {'current': curve, 'side': [(s, v + 4.5) for s, v in curve],
                                          'twin': curve[:1]}, ('current', 'side', 'twin'), {'dropped': {'twin': 2}})
    assert (verdict.ruler, verdict.ruler_from_twin) == (race.RULER, False)
    assert rows['side'].verdict == race.AHEAD and rows['twin'].verdict == race.LEFT


def test_bridge4_a_row_with_second_half_probes_did_not_leave_before_it(tmp_path):
    curve = [(500, 40), (1000, 50), (1500, 50), (2000, 50)]
    verdict, rows = verdict_of(tmp_path, {'current': curve, 'late': curve[:3], 'early': curve[:1]},
                               ('current', 'late', 'early'), {'dropped': {'late': 3, 'early': 1}})
    assert rows['late'].probes == 2 and rows['late'].verdict == rows['early'].verdict == race.LEFT
    before = [line for line in verdict.lines if 'before the second half' in line]
    assert len(before) == 1 and 'early' in before[0] and 'late' not in before[0]
    assert any('late' in line and 'left the race' in line for line in verdict.lines)


# ---------------------------------------------------------------- bridge-5: the history folder's drive is not there

def test_bridge5_a_missing_history_folder_is_said_and_read_again_when_it_is_back(tmp_path, trainer_home):  # noqa: F811
    inst, folder = make_trainer(tmp_path), tmp_path / 'drive' / 'history'
    (trainer_home / 'storage.json').write_text(json.dumps({'history_dir': str(folder)}), encoding='utf-8')
    answer = bridge.history_runs(inst)
    assert answer['ok'] is False and str(folder) in answer['message']
    assert not folder.exists()
    write_history(folder, [record('r1')])
    answer = bridge.history_runs(inst)
    assert answer['ok'] and [r['id'] for r in answer['runs']] == ['r1']
    folder.rename(tmp_path / 'unplugged')  # gone again after a good, remembered answer
    assert bridge.history_runs(inst)['ok'] is False
