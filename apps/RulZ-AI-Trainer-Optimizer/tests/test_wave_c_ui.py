"""Wave C in the UI: your Good / OK / Bad mark on the Runs tab and "Your runs" on the Recommend tab.

Driven through NiceGUI's user simulation as in test_wave_b_ui.py (no browser, no trainer, no GPU). The trainer's run
history is faked by monkeypatching bridge.history_runs; marks go to the temporary config folder of the env fixture.
"""
import asyncio
import json
import os
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nicegui import ui

from rulz_optimizer import bridge, estimate as estimate_mod, marks, recommend as recommend_mod, yourruns
from rulz_optimizer.ui import common, recommend_page
from test_audit_2026_12_ui import (env, find_runs, make_run, recommend_ready, settle,  # noqa: F401 (env is a fixture)
                                   wait_for, with_trainer)
from test_yourruns import hist, run as fake_run

SUBJECT = "myphotos"  # the trigger word recommend_ready's folder gives
CONFIG = {"optimizer": "adamw", "learning_rate": 0.0002, "lora_rank": 32, "lora_alpha": 16.0, "network_type": "lora",
          "lr_scheduler": "constant", "trigger_word": SUBJECT}


def past(rid, combined=None, **kw):
    """A history entry for the subject of recommend_ready's folder (history() sets its model)."""
    return fake_run(rid, combined, trigger=SUBJECT, datasets=(SUBJECT,), config=dict(CONFIG), **kw)


def history(h, *runs):
    """A history answer of the model the Recommend tab shows; runs of another subject keep their own."""
    return hist(*[dict(r, arch=h.state.model_id) for r in runs])


def your_labels(h):
    return h.labels('recommend')


async def open_path(h, base, path):
    select = await find_runs(h, base)
    select.set_value(str(path))
    return select


def mark_button(h, word):
    return h.button(word, 'runs')


def selected(h):
    return [w for w in ('Good', 'OK', 'Bad') if 'rz-on' in mark_button(h, w).classes]


def put_run_id(path: Path, rid: str) -> None:
    (path / 'status.json').write_text(json.dumps({'done': True, 'run_id': rid, 'started': 1234.5}), encoding='utf-8')


# ---------------------------------------------------------------------------------------------------------------------
# Runs tab: the mark
# ---------------------------------------------------------------------------------------------------------------------

def test_mark_set_change_and_clear_under_the_folder_key(env):
    async def scenario(h):
        base = h.tmp / 'runs'
        base.mkdir()
        path = make_run(base, 'runA')
        await open_path(h, base, path)
        await wait_for(lambda: 'Your mark' in h.labels('runs'), what='the mark control')
        assert 'Marks stay on this PC. The Recommend tab uses them to pick your best run.' in h.labels('runs')
        assert selected(h) == [] and not any(e.text == 'Clear' and e.visible for e in h.els(ui.button, None, 'runs'))
        key = marks.folder_key(path)
        h.click(mark_button(h, 'Good'))
        await wait_for(lambda: marks.get_mark(key) == 'good', what='the saved mark')
        await wait_for(lambda: selected(h) == ['Good'], what='the selection')
        entry = marks.load_marks()[key]
        assert entry['job'] == 'runA' and entry['folder'] == str(path)
        h.click(mark_button(h, 'Bad'))
        await wait_for(lambda: marks.get_mark(key) == 'bad' and selected(h) == ['Bad'], what='the changed mark')
        h.click(h.button('Clear', 'runs'))
        await wait_for(lambda: marks.get_mark(key) is None and selected(h) == [], what='the cleared mark')
        assert not h.button('Clear', 'runs').visible
    env(scenario)


def test_mark_is_kept_under_the_run_id_and_shown_on_open(env):
    async def scenario(h):
        base = h.tmp / 'runs'
        base.mkdir()
        path = make_run(base, 'runA')
        put_run_id(path, 'rid-1')
        marks.set_mark('rid-1', 'ok', folder=str(path), job='runA')
        await open_path(h, base, path)
        await wait_for(lambda: 'Your mark' in h.labels('runs'), what='the mark control')
        assert selected(h) == ['OK'], 'the saved mark shows on open'
        h.click(mark_button(h, 'Good'))
        await wait_for(lambda: marks.get_mark('rid-1') == 'good', what='the mark under the run id')
        assert marks.folder_key(path) not in marks.load_marks()
        assert marks.load_marks()['rid-1']['started'] == 1234.5
    env(scenario)


def test_a_save_error_keeps_the_old_selection(env):
    async def scenario(h):
        base = h.tmp / 'runs'
        base.mkdir()
        path = make_run(base, 'runA')
        key = marks.folder_key(path)
        marks.set_mark(key, 'ok', folder=str(path), job='runA')
        await open_path(h, base, path)
        await wait_for(lambda: 'Your mark' in h.labels('runs'), what='the mark control')
        assert selected(h) == ['OK']

        def locked(*args, **kwargs):
            raise marks.MarksUnreadable('marks.json could not be read: locked')

        env.monkeypatch.setattr(marks, 'set_mark', locked)
        h.click(mark_button(h, 'Bad'))
        await wait_for(lambda: 'Could not save the mark: marks.json could not be read: locked' in h.labels('runs'),
                       what='the muted error line')
        assert selected(h) == ['OK']
        assert marks.get_mark(key) == 'ok'
    env(scenario)


# ---------------------------------------------------------------------------------------------------------------------
# Recommend tab: Your runs
# ---------------------------------------------------------------------------------------------------------------------

class Slow:
    """bridge.history_runs stand-in: the first call waits until released; the answers come from a list."""

    def __init__(self, *answers):
        self.answers, self.calls, self.gate = list(answers), 0, threading.Event()

    def __call__(self, inst):
        self.calls += 1
        n = self.calls
        if n == 1:
            self.gate.wait(8)
        return self.answers[min(n, len(self.answers)) - 1]


def test_reading_line_then_best_run_with_its_reason(env):
    with_trainer(env, env.tmp)
    slow = Slow()
    env.monkeypatch.setattr(bridge, 'history_runs', slow)

    async def scenario(h):
        slow.answers = [history(h, past('a', 70, job='elena_a'), past('b', 80, job='elena_b', votes=[('a', 'won'), ('a', 'won')]),
                                past('c', 60, job='elena_c'),
                                fake_run('m', 99, trigger='maria', datasets=('maria',), job='maria_1'))]
        await recommend_ready(h)
        await wait_for(lambda: 'Your runs' in your_labels(h), what='the section')
        assert recommend_page.READING_LINE in your_labels(h)
        slow.gate.set()
        await wait_for(lambda: recommend_page.READING_LINE not in your_labels(h), what='the answer')
        labels = your_labels(h)
        assert any(t.startswith('Best: elena_b (') for t in labels)
        assert 'elena_b: won 2 of 2 blind comparisons' in labels
        assert 'elena_a' in labels and 'elena_c' in labels
        assert '1 run of this model is of another subject; it is not compared.' in labels
        assert not any('maria' in t or '99' in t for t in labels), 'no score or name of another subject'
        order = [e.text for e in h.els(ui.label, None, 'recommend')]
        assert order.index('Recommended settings') < order.index('Your runs')
        icons = [e.props.get('name') for e in h.els(ui.icon, None, 'recommend')]
        assert 'history' in icons
    env(scenario)


def test_marks_come_first_and_name_the_reason(env):
    with_trainer(env, env.tmp)

    async def scenario(h):
        marks.set_mark('a', 'good', job='elena_a')
        env.monkeypatch.setattr(bridge, 'history_runs', lambda inst: history(h, past('a', 50, job='elena_a'),
                                                                             past('b', 90, job='elena_b')))
        await recommend_ready(h)
        await wait_for(lambda: any(t.startswith('Best:') for t in your_labels(h)), what='the best run')
        assert 'Best: elena_a (marked Good).' in your_labels(h)
        assert 'elena_a: Good' in your_labels(h)
    env(scenario)


def test_no_trainer_gives_one_muted_line(env):
    async def scenario(h):
        await recommend_ready(h)
        await wait_for(lambda: recommend_page.NO_TRAINER_LINE in your_labels(h), what='the message')
        assert recommend_page.READING_LINE not in your_labels(h)
        assert not any(e.text == "Use this run's recipe" for e in h.els(ui.button, None, 'recommend'))
    env(scenario)


def test_history_not_ok_gives_its_message(env):
    with_trainer(env, env.tmp)
    env.monkeypatch.setattr(bridge, 'history_runs', lambda inst: {'ok': False, 'message': 'Your runs need a newer RulZ AI Trainer.'})

    async def scenario(h):
        await recommend_ready(h)
        await wait_for(lambda: 'Your runs need a newer RulZ AI Trainer.' in your_labels(h), what='the message')
        assert not any(t.startswith('Your runs on this model') for t in your_labels(h))
    env(scenario)


def test_no_runs_of_this_model_and_subject(env):
    with_trainer(env, env.tmp)

    async def scenario(h):
        env.monkeypatch.setattr(bridge, 'history_runs', lambda inst: history(h, fake_run('m', 99, trigger='maria', datasets=('maria',))))
        await recommend_ready(h)
        await wait_for(lambda: recommend_page.NO_RUNS_LINE in your_labels(h), what='the line')
        assert '1 run of this model is of another subject; it is not compared.' in your_labels(h)
        assert not any(e.text == "Use this run's recipe" for e in h.els(ui.button, None, 'recommend'))
    env(scenario)


def two_runs(h):
    return history(h, past('a', 78, job='elena_v3'), past('b', 60, job='elena_v2'))


def test_setting_lines_under_the_reasons(env):
    with_trainer(env, env.tmp)

    async def scenario(h):
        env.monkeypatch.setattr(bridge, 'history_runs', lambda inst: two_runs(h))
        await recommend_ready(h)
        await wait_for(lambda: any(t.startswith('Your runs on this model') for t in your_labels(h)), what='the lines')
        labels = your_labels(h)
        assert any(t.startswith('Your runs on this model: 2 runs; best (combined 78) used 32.') for t in labels)
        assert any('used the same value' in t for t in labels)  # network_type, lora_alpha ...
    env(scenario)


async def use_recipe(h):
    await wait_for(lambda: any(e.text == "Use this run's recipe" for e in h.els(ui.button, None, 'recommend')),
                   what='the recipe button')
    h.click(h.button("Use this run's recipe", 'recommend'))
    await wait_for(lambda: h.open_dialogs(), what='the dialog')


def test_recipe_dialog_lists_changes_and_cancel_changes_nothing(env):
    with_trainer(env, env.tmp)

    async def scenario(h):
        env.monkeypatch.setattr(bridge, 'history_runs', lambda inst: two_runs(h))
        await recommend_ready(h)
        before = h.state.rec
        await use_recipe(h)
        texts = h.dialog_labels()
        assert 'Use the recipe of elena_v3?' in texts
        old = h.state.rec.choices
        assert f"optimizer: {old['optimizer'].value} -> adamw" in texts and f"lora_rank: {old['lora_rank'].value} -> 32" in texts
        assert 'network_type: lora (same)' in texts
        assert 'Steps, save and probe intervals, batch size and datasets stay as recommended.' in texts
        h.click(h.dialog_button('Cancel'))
        await settle(0.2)
        assert h.state.rec is before and not h.open_dialogs()
        assert not [e for e in h.els(ui.label, lambda e: e.text == 'Your run', 'recommend')]
    env(scenario)


def test_use_recipe_then_undo(env):
    with_trainer(env, env.tmp)

    async def scenario(h):
        env.monkeypatch.setattr(bridge, 'history_runs', lambda inst: two_runs(h))
        await recommend_ready(h)
        before = h.state.rec
        await use_recipe(h)
        h.click(h.dialog_button('Use recipe'))
        await wait_for(lambda: h.state.rec is not before, what='the new recommendation')
        rec = h.state.rec
        assert rec.choices['lora_rank'].value == 32 and rec.choices['optimizer'].value == 'adamw'
        assert rec.steps == before.steps and rec.choices['lora_rank'].origin == yourruns.YOUR_RUN
        await wait_for(lambda: 'Using the recipe of elena_v3.' in your_labels(h), what='the status line')
        chips = h.els(ui.label, lambda e: e.text == 'Your run', 'recommend')
        assert len(chips) >= 5
        assert any(t == 'From your run elena_v3 (marked Good).' or t.startswith('From your run elena_v3 (')
                   for t in your_labels(h))
        assert not any(e.text == "Use this run's recipe" for e in h.els(ui.button, None, 'recommend'))
        # a copied row never shows a Guess chip: only rows still on the knowledge's defaults do
        rows = {k for k, c in rec.choices.items() if c.origin == yourruns.YOUR_RUN}
        guesses = [e for e in h.els(ui.label, lambda e: e.text == 'Guess', 'recommend')]
        assert len(guesses) == sum(1 for k, c in rec.choices.items()
                                   if c.origin != yourruns.YOUR_RUN and c.confidence == 'GUESS')
        assert len(chips) == len(rows)
        h.click(h.button('Undo', 'recommend'))
        await wait_for(lambda: h.state.rec is before, what='the old recommendation back')
        assert not h.els(ui.label, lambda e: e.text == 'Your run', 'recommend')
        assert any(e.text == "Use this run's recipe" for e in h.els(ui.button, None, 'recommend'))
    env(scenario)


def test_an_unusable_value_shows_in_the_dialog_and_changes_nothing(env):
    with_trainer(env, env.tmp)

    async def scenario(h):
        env.monkeypatch.setattr(bridge, 'history_runs', lambda inst: two_runs(h))
        await recommend_ready(h)
        before = h.state.rec

        def refuse(rec, values, run):
            raise ValueError('The value 3.5 of lora_rank in your run cannot be used.')

        env.monkeypatch.setattr(yourruns, 'apply_recipe', refuse)
        await use_recipe(h)
        h.click(h.dialog_button('Use recipe'))
        await wait_for(lambda: 'The value 3.5 of lora_rank in your run cannot be used.' in h.dialog_labels(),
                       what='the message in the dialog')
        assert h.open_dialogs() and h.state.rec is before
    env(scenario)


def test_yaml_header_names_the_copied_values(env):
    with_trainer(env, env.tmp)

    async def scenario(h):
        env.monkeypatch.setattr(bridge, 'history_runs', lambda inst: two_runs(h))
        await recommend_ready(h)
        await use_recipe(h)
        h.click(h.dialog_button('Use recipe'))
        await wait_for(lambda: 'Using the recipe of elena_v3.' in your_labels(h), what='the recipe in use')
        h.field('Job name', ui.input, 'recommend').set_value('copied')
        h.click(h.button('Save YAML', 'recommend'))
        path = common.export_dir() / 'copied.yaml'
        await wait_for(path.exists, what='the saved file')
        lines = path.read_text(encoding='utf-8').splitlines()
        header = [x for x in lines if x.startswith('# Values from your run elena_v3: ')]
        assert len(header) == 1
        keys = header[0].split(': ', 1)[1].split(', ')
        assert 'lora_rank' in keys and 'optimizer' in keys
        text = path.read_text(encoding='utf-8')
        assert 'lora_rank: 32' in text and 'optimizer: adamw' in text
    env(scenario)


def test_estimate_is_refreshed_with_the_history_families(env):
    with_trainer(env, env.tmp)
    seen = []

    def fake_speeds(roots, arch_of=None):
        seen.append(arch_of)
        return []

    env.monkeypatch.setattr(estimate_mod, 'run_speeds', fake_speeds)
    slow = Slow()
    env.monkeypatch.setattr(bridge, 'history_runs', slow)

    async def scenario(h):
        slow.answers = [history(h, past('a', 78, job='elena_v3', alias='a-1'))]
        await recommend_ready(h)
        await wait_for(lambda: seen, what='the first estimate')
        assert seen[0] is None, 'the first estimate does not wait for the history'
        slow.gate.set()
        await wait_for(lambda: len(seen) >= 2, what='the refreshed estimate')
        assert seen[-1] == {'a': h.state.model_id, 'a-1': h.state.model_id}
    env(scenario)


def test_a_stale_history_answer_is_ignored(env):
    with_trainer(env, env.tmp)
    slow = Slow()
    env.monkeypatch.setattr(bridge, 'history_runs', slow)

    async def scenario(h):
        slow.answers = [history(h, past('old', 70, job='old_run')), history(h, past('new', 70, job='new_run'))]
        await recommend_ready(h)  # the first history call is waiting
        await wait_for(lambda: slow.calls == 1, what='the first history call')
        h.click(h.button('Recommend settings', 'recommend'))
        await wait_for(lambda: slow.calls == 2, what='the second history call')
        await wait_for(lambda: any(t.startswith('Best: new_run') for t in your_labels(h)), what='the newer answer')
        slow.gate.set()
        await settle(0.5)
        labels = your_labels(h)
        assert any(t.startswith('Best: new_run') for t in labels)
        assert not any('old_run' in t for t in labels)
        assert recommend_page.READING_LINE not in labels
    env(scenario)


def test_an_older_history_answer_arriving_during_a_newer_click_is_not_drawn(env):
    with_trainer(env, env.tmp)
    slow = Slow()
    env.monkeypatch.setattr(bridge, 'history_runs', slow)
    real = recommend_mod.recommend
    gate, entered = threading.Event(), []

    def slow_recommend(*args, **kwargs):
        entered.append(1)
        if len(entered) > 1:
            gate.wait(8)  # the second click's recommendation takes its time
        return real(*args, **kwargs)

    env.monkeypatch.setattr(recommend_mod, 'recommend', slow_recommend)

    async def scenario(h):
        slow.answers = [history(h, past('old', 70, job='old_run')), history(h, past('new', 70, job='new_run'))]
        await recommend_ready(h)
        await wait_for(lambda: slow.calls == 1, what='the first history call')
        h.click(h.button('Recommend settings', 'recommend'))
        await wait_for(lambda: len(entered) == 2, what='the second recommendation')
        slow.gate.set()  # the first click's history answer arrives while the second recommendation is computed
        await settle(0.5)
        labels = your_labels(h)
        assert not any('old_run' in t for t in labels), 'an answer for the older click is never drawn'
        assert recommend_page.READING_LINE in labels
        gate.set()
        await wait_for(lambda: any(t.startswith('Best: new_run') for t in your_labels(h)), what='the newer answer')
        assert slow.calls == 2 and not any('old_run' in t for t in your_labels(h))
    env(scenario)


def test_a_failed_recommend_reads_the_shown_recommendations_runs_again(env):
    with_trainer(env, env.tmp)
    calls = []

    async def scenario(h):
        def answer(inst):
            calls.append(1)
            return two_runs(h)

        env.monkeypatch.setattr(bridge, 'history_runs', answer)
        await recommend_ready(h)
        await wait_for(lambda: any(t.startswith('Best: elena_v3') for t in your_labels(h)), what='the first answer')
        before, n = h.state.rec, len(calls)

        def broken(*args, **kwargs):
            raise RuntimeError('knowledge damaged')

        env.monkeypatch.setattr(recommend_mod, 'recommend', broken)
        h.click(h.button('Recommend settings', 'recommend'))
        await wait_for(lambda: len(calls) > n, what='the history read again')
        await wait_for(lambda: any(t.startswith('Best: elena_v3') for t in your_labels(h)), what='the runs again')
        assert h.state.rec is before and recommend_page.READING_LINE not in your_labels(h)
    env(scenario)


def test_folder_mark_is_saved_with_the_config_time(env):
    async def scenario(h):
        base = h.tmp / 'runs'
        base.mkdir()
        path = make_run(base, 'runA')
        assert marks.run_id_of(path) is None
        os.utime(path / 'config.yaml', (1_700_000_123.25, 1_700_000_123.25))
        await open_path(h, base, path)
        await wait_for(lambda: 'Your mark' in h.labels('runs'), what='the mark control')
        h.click(mark_button(h, 'Good'))
        key = marks.folder_key(path)
        await wait_for(lambda: marks.get_mark(key) == 'good', what='the saved mark')
        assert marks.load_marks()[key]['started'] == 1_700_000_123.25
    env(scenario)


def test_ask_ai_context_names_the_copied_run(env):
    with_trainer(env, env.tmp)

    async def scenario(h):
        from rulz_optimizer import advisor
        env.monkeypatch.setattr(bridge, 'history_runs', lambda inst: two_runs(h))
        await recommend_ready(h)
        await use_recipe(h)
        h.click(h.dialog_button('Use recipe'))
        await wait_for(lambda: 'Using the recipe of elena_v3.' in your_labels(h), what='the recipe in use')
        text = advisor.build_context(None, h.state.model_id, rec=h.state.rec)
        assert 'your run elena_v3' in text
    env(scenario)
