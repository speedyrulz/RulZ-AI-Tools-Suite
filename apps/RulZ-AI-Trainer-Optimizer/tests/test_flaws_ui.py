"""Remembered flaw ticks on the Runs tab, and the flaws list under "Did the fix work?" (NiceGUI user simulation)."""
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from nicegui import ui

from rulz_optimizer import flaws, flawspot, marks, settings
from rulz_optimizer.ui import common, runs_page
from test_audit_2026_12_ui import env, find_runs, make_run, settle, wait_for  # noqa: F401 (env is a fixture)
from test_wave_b_ui import write_record


def knowledge():
    return common.get_knowledge()[0]


def label_of(sid):
    return knowledge().symptoms[sid].label


def box(h, text):
    (found,) = h.els(ui.checkbox, lambda e: e.text == text, 'runs')
    return found


def reviewed(h):
    return box(h, runs_page.REVIEWED_LABEL)


def key_of(path):
    return runs_page.load_mark_info(path, None)[0]


def saved(path):
    return flaws.after_saves(flaws.get, key_of(path))


async def show(h, select, path):
    select.set_value(str(path))
    await wait_for(lambda: str(getattr(h.state.run, 'path', '')) == str(path), what='the run')
    await settle(0.1)


def two_runs(h):
    base = h.tmp / 'runs'
    base.mkdir()
    return base, make_run(base, 'runA'), make_run(base, 'runB')


@pytest.mark.parametrize('look', ['old', 'new'])
def test_ticks_are_saved_and_restored_after_switching_and_reopening(env, look):
    settings.get().ui = look

    async def scenario(h):
        base, a, b = two_runs(h)
        h.field('Another folder to search (a run folder or a folder of runs)', ui.input, 'runs').set_value(str(base))
        h.click(h.els(ui.button, lambda e: e.text == 'Find runs' and 'rz-run-only' not in e.classes, 'runs')[0])
        select = h.field('Run', ui.select, 'runs')
        await wait_for(lambda: bool(select.options), what='the run list')
        await show(h, select, a)
        assert runs_page.REVIEWED_HINT in h.labels('runs')
        box(h, label_of('burned')).set_value(True)
        box(h, label_of('plastic_skin')).set_value(True)
        box(h, label_of('plastic_skin')).set_value(False)
        reviewed(h).set_value(True)
        await settle(0.2)
        assert saved(a)['ticked'] == ['burned'] and saved(a)['reviewed'] is True
        await show(h, select, b)
        assert box(h, label_of('burned')).value is False and reviewed(h).value is False
        await show(h, select, a)
        assert box(h, label_of('burned')).value is True and reviewed(h).value is True
        # reopening the same run ("Reload run") keeps them too, and they count in Propose fixes
        await h.state.open_run(str(a))
        assert box(h, label_of('burned')).value is True
        h.click(h.button('Propose fixes', 'runs'))
        await wait_for(lambda: any(p.symptom == 'burned' for p in h.state.proposals), what='the fix for the tick')

    env(scenario)


def test_a_failed_save_shows_a_line_and_the_next_one_clears_it(env):
    real = flaws.change

    def broken(*args):
        raise OSError('disk full')

    async def scenario(h):
        base, a, _b = two_runs(h)
        await show(h, await find_runs(h, base), a)
        env.monkeypatch.setattr(flaws, 'change', broken)
        box(h, label_of('burned')).set_value(True)
        await wait_for(lambda: 'Could not save your ticks: disk full' in h.labels('runs'), what='the line')
        env.monkeypatch.setattr(flaws, 'change', real)
        reviewed(h).set_value(True)
        await wait_for(lambda: 'Could not save your ticks: disk full' not in h.labels('runs'), what='no line')
        assert saved(a)['ticked'] == ['burned']

    env(scenario)


def test_unreadable_ticks_are_said_and_not_written_over(env):
    real = flaws.get

    def locked(key):
        raise PermissionError('locked')

    async def scenario(h):
        base, a, _b = two_runs(h)
        flaws.change(key_of(a), {'plastic_skin': True})
        env.monkeypatch.setattr(flaws, 'get', locked)
        await show(h, await find_runs(h, base), a)
        assert any(t.startswith('Could not read your saved ticks') for t in h.labels('runs'))
        box(h, label_of('burned')).set_value(True)
        await settle(0.2)
        env.monkeypatch.setattr(flaws, 'get', real)
        assert saved(a)['ticked'] == ['plastic_skin']

    env(scenario)


def test_fast_clicks_keep_the_last_state_and_loading_is_off_the_ui_thread(env):
    real_change, real_get, gate, threads = flaws.change, flaws.get, threading.Event(), []

    def slow(*args):
        gate.wait(5)
        real_change(*args)

    def get(key):
        threads.append(threading.get_ident())
        return real_get(key)

    async def scenario(h):
        base, a, _b = two_runs(h)
        env.monkeypatch.setattr(flaws, 'get', get)
        await show(h, await find_runs(h, base), a)
        assert threads and h.loop_thread not in threads
        env.monkeypatch.setattr(flaws, 'change', slow)
        burned = box(h, label_of('burned'))
        for on in (True, False, True, False, True):
            burned.set_value(on)
        box(h, label_of('plastic_skin')).set_value(True)
        gate.set()
        await settle(0.3)
        assert saved(a)['ticked'] == ['burned', 'plastic_skin']

    env(scenario)


def test_ticks_added_by_the_ai_are_saved(env):
    async def scenario(h):
        base, a, _b = two_runs(h)
        await show(h, await find_runs(h, base), a)
        spotter = runs_page.FlawSpotter.__new__(runs_page.FlawSpotter)
        spotter.boxes = {'burned': box(h, label_of('burned'))}
        spotter.suggested = {'burned': type('B', (), {'value': True})()}
        env.monkeypatch.setattr(ui, 'notify', lambda *a, **k: None)
        spotter.add_ticks()
        await settle(0.2)
        assert saved(a)['ticked'] == ['burned']

    env(scenario)


@pytest.mark.parametrize('look', ['old', 'new'])
def test_the_flaw_list_follows_ticks_review_and_mark(env, look):
    settings.get().ui = look

    async def scenario(h):
        base = h.tmp / 'runs'
        base.mkdir()
        parent, child = make_run(base, 'runA'), make_run(base, 'runA_v2')
        write_record('runA_v2', parent, 'runA')  # its fix is for plastic_skin
        flaws.change(key_of(parent), {'burned': True}, True)
        marks.set_mark(key_of(parent), 'good')
        h.field('Another folder to search (a run folder or a folder of runs)', ui.input, 'runs').set_value(str(base))
        h.click(h.els(ui.button, lambda e: e.text == 'Find runs' and 'rz-run-only' not in e.classes, 'runs')[0])
        select = h.field('Run', ui.select, 'runs')
        await wait_for(lambda: bool(select.options), what='the run list')
        await show(h, select, child)
        labels = h.labels('runs')
        assert 'Your mark: Good before, none now' in labels
        skin, burned = label_of('plastic_skin'), label_of('burned')
        assert f'Not reviewed: {skin} (seen by you)' in labels
        assert 'You have not marked the new run as looked at.' in labels
        ticks_box = box(h, burned)
        reviewed(h).set_value(True)
        await wait_for(lambda: f'Gone: {skin} (seen by you)' in h.labels('runs'), what='gone')
        assert f'Gone: {burned} (seen by you)' in h.labels('runs')
        ticks_box.set_value(True)
        await wait_for(lambda: f'Still there: {burned} (seen by you)' in h.labels('runs'), what='still there')
        assert box(h, burned) is ticks_box  # only the list was redrawn
        bad = h.els(ui.button, lambda e: e.text == 'Bad', 'runs')[0]
        h.click(bad)
        await wait_for(lambda: 'Your mark: Good before, Bad now' in h.labels('runs'), what='the mark')
        icons = [e.props.get('name') for e in h.els(ui.icon, None, 'runs')]
        assert 'check_circle' in icons and 'error' in icons

    env(scenario)


def test_a_second_page_of_the_same_run_removes_nothing_it_did_not_change(env):
    async def scenario(h):
        base, a, _b = two_runs(h)
        await show(h, await find_runs(h, base), a)
        flaws.change(key_of(a), {'burned': True}, True)  # saved by another tab after this page loaded
        box(h, label_of('plastic_skin')).set_value(True)
        await settle(0.2)
        assert saved(a)['ticked'] == ['burned', 'plastic_skin'] and saved(a)['reviewed'] is True

    env(scenario)


def test_a_save_that_fails_after_switching_runs_is_notified(env):
    gate, notes = threading.Event(), []

    def broken(*args):
        gate.wait(5)
        raise OSError('disk full')

    async def scenario(h):
        base, a, b = two_runs(h)
        select = await find_runs(h, base)
        await show(h, select, a)
        env.monkeypatch.setattr(flaws, 'change', broken)
        env.monkeypatch.setattr(ui, 'notify', lambda text, **kw: notes.append(text))
        box(h, label_of('burned')).set_value(True)
        select.set_value(str(b))  # the next run loads behind the held save
        await settle(0.1)
        gate.set()
        await wait_for(lambda: notes, what='the notification')
        assert notes == ['Could not save your ticks for runA: disk full']

    env(scenario)


@pytest.mark.parametrize('look', ['old', 'new'])
def test_unreadable_ticks_of_the_new_run_are_said_under_the_comparison(env, look):
    settings.get().ui = look
    real = flaws.get

    async def scenario(h):
        base = h.tmp / 'runs'
        base.mkdir()
        parent, child = make_run(base, 'runA'), make_run(base, 'runA_v2')
        write_record('runA_v2', parent, 'runA')
        key = key_of(child)

        def get(k):
            if k == key:
                raise PermissionError('locked')
            return real(k)

        env.monkeypatch.setattr(flaws, 'get', get)
        h.field('Another folder to search (a run folder or a folder of runs)', ui.input, 'runs').set_value(str(base))
        h.click(h.els(ui.button, lambda e: e.text == 'Find runs' and 'rz-run-only' not in e.classes, 'runs')[0])
        select = h.field('Run', ui.select, 'runs')
        await wait_for(lambda: bool(select.options), what='the run list')
        await show(h, select, child)
        said = 'Could not compare the flaws: your saved ticks for this run could not be read: locked'
        assert said in h.labels('runs')
        reviewed(h).set_value(True)  # redrawn: still nothing is claimed from the ticks
        await settle(0.2)
        labels = h.labels('runs')
        assert said in labels and 'You have not marked the new run as looked at.' not in labels
        assert not any(t.startswith(('Gone:', 'Not reviewed:')) for t in labels)

    env(scenario)


def test_a_look_from_before_the_run_finished_is_taken_back(env):
    async def scenario(h):
        base, a, _b = two_runs(h)
        flaws.change(key_of(a), reviewed=True, seen={'step': 1, 'finished': False})
        await show(h, await find_runs(h, base), a)
        assert reviewed(h).value is False and runs_page.REVIEW_OUTDATED in h.labels('runs')
        reviewed(h).set_value(True)
        await settle(0.2)
        assert runs_page.REVIEW_OUTDATED not in h.labels('runs')
        assert saved(a)['seen']['finished'] is True

    env(scenario)
