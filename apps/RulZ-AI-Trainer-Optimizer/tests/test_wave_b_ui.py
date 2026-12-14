"""Wave B in the UI: the export log, "Did the fix work?" and the "Live check" of a run that is not finished.

Driven through NiceGUI's user simulation as in test_wave_a_ui.py (no browser, no trainer, no GPU). The Live check timer
is not waited for (60 s): its tick function is called directly.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nicegui import ui

from rulz_optimizer import lineage, settings
from rulz_optimizer.ui import runs_page
from test_audit_2026_12_ui import (env, find_runs, make_run, open_run_and_propose,  # noqa: F401 (env is a fixture)
                                   runs_buttons, settle, wait_for)


def exports_lines() -> list[dict]:
    path = lineage.exports_path()
    return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines()] if path.exists() else []


def write_record(job: str, parent_path: Path, parent_job: str, fixes=None) -> None:
    row = {'job': job, 'parent_path': str(parent_path), 'parent_job': parent_job,
           'fixes': fixes if fixes is not None else [{'symptom': 'plastic_skin', 'set': {'learning_rate': 'mul 0.5'}}],
           'config_path': str(parent_path / 'next.yaml'), 'time': '2026-12-13T10:00:00'}
    path = lineage.exports_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(row) + '\n')


def make_better_child(base: Path, name: str) -> Path:
    child = make_run(base, name)
    (child / 'likeness.jsonl').write_text(
        json.dumps({'step': 100, 'combined_norm_ema': 80, 'face_norm': 90, 'body_norm': 70}) + '\n', encoding='utf-8')
    return child


def make_running(base: Path, name: str, log: str) -> Path:
    path = make_run(base, name)
    (path / 'status.json').write_text(json.dumps({'step': 5}), encoding='utf-8')
    (path / 'train.log').write_text(log, encoding='utf-8')
    return path


async def open_path(h, base: Path, path: Path):
    select = await find_runs(h, base)
    select.set_value(str(path))
    return select


# ---------------------------------------------------------------------------------------------------------------------
# F1: the export log and "Did the fix work?"
# ---------------------------------------------------------------------------------------------------------------------

def test_saving_a_next_config_logs_one_line_with_the_ticked_fixes(env):
    async def scenario(h):
        base = h.tmp / 'runs'
        base.mkdir()
        make_run(base, 'runA')
        await open_run_and_propose(h, base)
        assert exports_lines() == []
        h.click(runs_buttons(h)['Save YAML'])
        await wait_for(lambda: len(exports_lines()) == 1, what='the export log line')
        row = exports_lines()[0]
        assert row['parent_job'] == 'runA' and row['parent_path'] == str(base / 'runA')
        assert row['job'].startswith('runA') and Path(row['config_path']).is_file()
        assert row['fixes'], 'the ticked fixes are in the line'
        assert all(isinstance(f['set'], dict) for f in row['fixes'])
        await settle(0.2)
        assert not any(t.startswith('Could not note') for t in h.labels('runs'))
    env(scenario)


def test_a_log_that_cannot_be_written_does_not_fail_the_export(env):
    def broken(*args, **kwargs):
        raise OSError('disk full')

    env.monkeypatch.setattr(lineage, 'record_export', broken)

    async def scenario(h):
        base = h.tmp / 'runs'
        base.mkdir()
        make_run(base, 'runA')
        await open_run_and_propose(h, base)
        h.click(runs_buttons(h)['Save YAML'])
        await wait_for(lambda: 'Could not note where this config came from: disk full' in h.labels('runs'),
                       what='the muted line')
        assert any(t.startswith('Saved ') for t in h.labels('runs')), 'the export itself still counts as done'
    env(scenario)


def test_child_run_shows_did_the_fix_work_with_the_verdict(env):
    async def scenario(h):
        base = h.tmp / 'runs'
        base.mkdir()
        make_run(base, 'runA')
        child = make_better_child(base, 'runA_v2')
        write_record('runA_v2', base / 'runA', 'runA')
        await open_path(h, base, child)
        await wait_for(lambda: 'Did the fix work?' in h.labels('runs'), what='the section')
        labels = h.labels('runs')
        assert 'Compared with runA, the run this config was made from.' in labels
        assert any(t.startswith('Better') for t in labels)
        assert 'Fixes applied' in labels
        assert any('learning_rate mul 0.5' in t for t in labels)
        assert any(t.startswith('Settings that differ') for t in [e.props.get('label') or '' for e in
                                                                   h.els(ui.expansion, None, 'runs')])
        assert "To overlay both runs' likeness, open them on RulZ AI Trainer's Previous Runs page." in labels
        icons = [e.props.get('name') for e in h.els(ui.icon, None, 'runs')]
        assert 'compare_arrows' in icons and 'trending_up' in icons
        # the section sits after the chart section and before Best checkpoints
        order = [e.text for e in h.els(ui.label, None, 'runs')]
        assert order.index('Did the fix work?') < order.index('Best checkpoints')
    env(scenario)


def test_no_fixes_ticked_says_so(env):
    async def scenario(h):
        base = h.tmp / 'runs'
        base.mkdir()
        make_run(base, 'runA')
        child = make_run(base, 'runA_v2')
        write_record('runA_v2', base / 'runA', 'runA', fixes=[])
        await open_path(h, base, child)
        await wait_for(lambda: 'Did the fix work?' in h.labels('runs'), what='the section')
        assert 'No fixes were ticked.' in h.labels('runs')
        assert not any(t.startswith('Better') or t.startswith('Worse') for t in h.labels('runs'))
    env(scenario)


def test_parent_missing_shows_one_not_found_line(env):
    async def scenario(h):
        base = h.tmp / 'runs'
        base.mkdir()
        child = make_run(base, 'runA_v2')
        write_record('runA_v2', h.tmp / 'gone' / 'ghost', 'ghost')
        await open_path(h, base, child)
        await wait_for(lambda: 'Did the fix work?' in h.labels('runs'), what='the section')
        labels = h.labels('runs')
        assert ('This config was made from ghost, but that run folder was not found. '
                'Add its folder under Find runs.') in labels
        assert 'Fixes applied' not in labels
    env(scenario)


def test_no_record_means_no_section(env):
    async def scenario(h):
        base = h.tmp / 'runs'
        base.mkdir()
        child = make_run(base, 'runA')
        await open_path(h, base, child)
        await wait_for(lambda: 'Best checkpoints' in h.labels('runs'), what='the run page')
        assert 'Did the fix work?' not in h.labels('runs')
    env(scenario)


# ---------------------------------------------------------------------------------------------------------------------
# F3: the Live check
# ---------------------------------------------------------------------------------------------------------------------

def test_running_run_with_out_of_memory_shows_a_warning(env):
    async def scenario(h):
        base = h.tmp / 'runs'
        base.mkdir()
        path = make_running(base, 'runA', 'RuntimeError: CUDA out of memory. Tried to allocate 2 GiB')
        await open_path(h, base, path)
        await wait_for(lambda: 'Live check' in h.labels('runs'), what='the Live check')
        labels = h.labels('runs')
        warnings = [t for t in labels if t.startswith(('Problem:', 'Warning:'))]
        assert warnings and any('memory' in t.lower() for t in warnings)
        assert any(t.startswith('Data from ') for t in labels)
        assert 'This view checks for new data every minute. A vast.ai run is only as fresh as its last pull.' in labels
        assert 'No warning signs so far.' not in labels
        assert any(e.text == 'Reload run' for e in h.els(ui.button, None, 'runs'))
        order = [e.text for e in h.els(ui.label, None, 'runs')]
        assert order.index('Live check') < order.index('Best checkpoints')
        assert order.index('Live check') < order.index(str(path)), 'above the chart section'
        assert len(h.els(ui.timer, None, 'runs')) == 1
    env(scenario)


def test_running_clean_run_says_no_warning_signs(env):
    async def scenario(h):
        base = h.tmp / 'runs'
        base.mkdir()
        path = make_running(base, 'runA', 'step 1/1000 loss 0.1 avg 0.1 lr 0.001\n')
        await open_path(h, base, path)
        await wait_for(lambda: 'Live check' in h.labels('runs'), what='the Live check')
        assert 'No warning signs so far.' in h.labels('runs')
        assert not any(t.startswith(('Problem:', 'Warning:')) for t in h.labels('runs'))
    env(scenario)


def test_finished_run_has_no_live_check_and_no_timer(env):
    async def scenario(h):
        base = h.tmp / 'runs'
        base.mkdir()
        path = make_run(base, 'runA')  # the fixture's status.json says done
        await open_path(h, base, path)
        await wait_for(lambda: 'Best checkpoints' in h.labels('runs'), what='the run page')
        assert 'Live check' not in h.labels('runs')
        assert h.els(ui.timer, None, 'runs') == []
        assert getattr(h.state, 'live_check', None) is None
    env(scenario)


def test_tick_updates_only_the_section_and_stops_when_the_run_finishes(env):
    async def scenario(h):
        base = h.tmp / 'runs'
        base.mkdir()
        path = make_running(base, 'runA', 'step 1/1000 loss 0.1 avg 0.1 lr 0.001\n')
        await open_path(h, base, path)
        await wait_for(lambda: 'Live check' in h.labels('runs'), what='the Live check')
        live = h.state.live_check
        # a flaw the user ticks must survive a tick
        boxes = h.els(ui.checkbox, None, 'runs')
        if boxes:
            boxes[0].set_value(True)
        (path / 'train.log').write_text('RuntimeError: CUDA out of memory.\n', encoding='utf-8')
        await live.tick()
        assert any(t.startswith(('Problem:', 'Warning:')) for t in h.labels('runs'))
        assert 'No warning signs so far.' not in h.labels('runs')
        assert not live.stopped
        if boxes:
            assert boxes[0].value is True, 'the ticked flaw stays'
        # a read error: one muted line, the timer keeps going
        real = runs_page.read_live

        def broken(_path):
            raise OSError('share went away')

        env.monkeypatch.setattr(runs_page, 'read_live', broken)
        await live.tick()
        assert any(t.startswith('Could not re-read the run') for t in h.labels('runs'))
        assert not live.stopped
        env.monkeypatch.setattr(runs_page, 'read_live', real)
        # the run finishes
        (path / 'status.json').write_text(json.dumps({'done': True}), encoding='utf-8')
        await live.tick()
        assert 'The run has finished. Reload run for the full diagnosis.' in h.labels('runs')
        assert live.stopped and not live.timer.active
        before = list(h.labels('runs'))
        await live.tick()  # a stopped check does nothing
        assert h.labels('runs') == before
    env(scenario)


def test_tick_stops_when_another_run_was_opened(env):
    async def scenario(h):
        base = h.tmp / 'runs'
        base.mkdir()
        first = make_running(base, 'runA', 'step 1/1000 loss 0.1 avg 0.1 lr 0.001\n')
        second = make_run(base, 'runB')
        select = await open_path(h, base, first)
        await wait_for(lambda: 'Live check' in h.labels('runs'), what='the Live check')
        live = h.state.live_check
        select.set_value(str(second))
        await wait_for(lambda: 'Live check' not in h.labels('runs'), what='the other run')
        await live.tick()
        assert live.stopped and not live.timer.active
        assert 'Live check' not in h.labels('runs')
    env(scenario)


def test_tick_skips_while_the_last_one_runs(env):
    async def scenario(h):
        base = h.tmp / 'runs'
        base.mkdir()
        path = make_running(base, 'runA', 'step 1/1000 loss 0.1 avg 0.1 lr 0.001\n')
        await open_path(h, base, path)
        await wait_for(lambda: 'Live check' in h.labels('runs'), what='the Live check')
        live = h.state.live_check
        live.busy = True
        (path / 'train.log').write_text('RuntimeError: CUDA out of memory.\n', encoding='utf-8')
        await live.tick()
        assert 'No warning signs so far.' in h.labels('runs'), 'skipped: nothing was re-read'
        live.busy = False
    env(scenario)
