"""The new look (0.39.0 preview): the switch in place, the rail and its places, recent runs, the running card, the trainer
card, each page's new parts, the page size, and that the old look's stylesheet is unchanged.

The pages are driven through NiceGUI's user simulation as in test_audit_2026_12_ui.py (no browser, no trainer, no GPU).
"""
import hashlib
import json
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from nicegui import ui

from rulz_optimizer import advisor, bridge, marks, settings
from rulz_optimizer.ui import common, theme
from rulz_optimizer.ui.new import frame as new_frame, icons, style
from test_audit_2026_12_ui import (Gate, env, find_runs, make_run, open_run_and_propose, recommend_ready,  # noqa: F401
                                   settle, wait_for, with_trainer)

OLD_CSS_SHA256 = 'a0d7953252ebc7fe3afd6887a49749b46ebe87484599c348cb3680e92a66a5e0'  # theme.CSS of 0.38.5


def new_look():
    settings.get().ui = 'new'


def all_els(h, cls=None, marker=None):
    out = [e for e in list(h.state.tabs.client.elements.values()) if not e.is_deleted]
    if cls is not None:
        out = [e for e in out if isinstance(e, cls)]
    if marker is not None:
        out = [e for e in out if marker in e.classes]
    return out


def use_page_buttons(h):
    """The new look has a second "Find runs" (the header) and "Recommend settings" (under the inputs): the shared helpers
    press the ones inside the page itself."""
    plain = type(h).button

    def button(text, tab=None, within=None):
        if text not in ('Find runs', 'Recommend settings'):
            return plain(h, text, tab, within)
        found = [b for b in all_els(h, ui.button) if b.text == text and 'rz-run-only' not in b.classes
                 and not any('rz-rec-go' in p.classes for p in b.ancestors())]
        assert len(found) == 1, text
        return found[0]

    h.button = button


def texts(root):
    return [e.text for e in root.descendants(include_self=True) if isinstance(e, ui.label)]


def press(el):
    """Fire the element's plain click listeners (the rail's rows are bare <button> elements)."""
    from nicegui import events
    hit = [ls for ls in el._event_listeners.values() if ls.type == 'click']
    assert hit, 'no click listener'
    for ls in hit:
        events.handle_event(ls.handler, events.GenericEventArguments(sender=el, client=el.client, args={}))


def place(h, key):
    return h.state.frame.places[key]


# ---------------------------------------------------------------- settings and stylesheet

def test_the_old_looks_stylesheet_is_unchanged():
    assert hashlib.sha256(theme.CSS.replace('\r\n', '\n').encode()).hexdigest() == OLD_CSS_SHA256


def test_every_new_rule_is_scoped_to_the_new_look():
    css = style.css()
    depth, buf, selectors = 0, '', []
    import re
    css = re.sub(r'/\*.*?\*/', '', css, flags=re.S)
    for ch in css:
        if ch == '{':
            head = buf.strip()
            if not head.startswith('@'):
                selectors.append(head)
            buf, depth = '', depth + 1
        elif ch == '}':
            buf, depth = '', depth - 1
        else:
            buf += ch
    assert depth == 0 and len(selectors) > 100
    loose = [s for sel in selectors for s in re.split(r',(?![^(]*\))', sel)
             if 'rz-new' not in s]
    assert loose == []


def test_the_colours_come_from_the_guide():
    dark, light = style.variables('dark'), style.variables('light')
    assert set(dark) == set(light) and dark['bg'] != light['bg']
    assert style.TOKENS.is_file() and '"ui/design/*"' in (style.TOKENS.parents[3] / 'pyproject.toml').read_text('utf-8')


def test_the_look_is_written_only_when_it_is_new(tmp_path, monkeypatch):
    monkeypatch.setenv('RULZ_OPT_CONFIG_DIR', str(tmp_path))
    settings.reset()
    try:
        settings.save()
        assert not {'ui', 'recent_runs'} & set(json.loads(settings.settings_path().read_text('utf-8')))
        new_look()
        settings.save()
        settings.reset()
        assert settings.get().ui == 'new'
        settings.settings_path().write_text('{"ui": "purple", "recent_runs": [1, "C:/a", null]}', 'utf-8')
        settings.reset()
        assert settings.get().ui == 'old' and settings.get().recent_runs == ['C:/a']
    finally:
        settings.reset()


def test_every_section_icon_exists():
    assert set(icons.SECTION_ICONS.values()) <= set(icons.ICONS)
    assert set(icons.SECTION_TINTS) <= set(icons.ICONS)
    assert {icon for _k, _n, icon in new_frame.PLACES} <= set(icons.ICONS)
    assert 'aria-hidden="true"' in icons.svg('flag')


@pytest.mark.parametrize('given, size', [(90, 90), (74, 75), (500, 110), ('100', 100), (92.4, 90), (93, 95),
                                         (None, None), ('x', None), (True, None), (float('nan'), None),
                                         (float('inf'), None)])
def test_page_size_steps(given, size):
    assert new_frame.clamp_zoom(given) == size


def test_the_page_size_is_stored_only_when_it_is_not_90():
    script = style.head_html(True)
    assert 'if (size === DEF) localStorage.removeItem(KEY); else localStorage.setItem' in script
    assert 'var on = true' in script and 'var on = false' in style.head_html(False)


# ---------------------------------------------------------------- the switch

def test_the_old_look_builds_nothing_of_the_new_one(env):
    async def scenario(h):
        assert not h.state.new and not h.state.new_built and h.state.frame is None
        assert not all_els(h, marker='rz-page-head') and not all_els(h, marker='rz-rail')
    env(scenario)


def test_switching_keeps_the_work_on_the_page_both_ways(env):
    make_run(env.tmp, 'runA')

    async def scenario(h):
        await recommend_ready(h)
        await open_run_and_propose(h, env.tmp)
        h.state.goto('runs')
        rec, run_, tabs = h.state.rec, h.state.run, h.state.tabs
        h.field('Your question', ui.textarea, 'advisor').set_value('why?')
        with h.state.tabs.client:
            common_switch(h, True)
            assert h.state.new and settings.get().ui == 'new'
            assert (h.state.rec, h.state.run, h.state.tabs) == (rec, run_, tabs)
            assert h.state.tabs.value == 'runs' and 'rz-current' in place(h, 'runs').classes
            assert 'runA' in texts(all_els(h, marker='rz-runs')[0])[0]
            common_switch(h, False)
            common_switch(h, True)
        assert len(all_els(h, marker='rz-rail')) == 1, 'built once, not at every switch'
        assert h.field('Your question', ui.textarea, 'advisor').value == 'why?'
        assert 'Export the next config' in h.labels('runs')
        with h.state.tabs.client:
            common_switch(h, False)
        assert settings.get().ui == 'old' and h.state.rec is rec and h.state.run is run_
    env(scenario)


def common_switch(h, new):
    if new:
        btn = next(e for e in all_els(h, ui.button) if e.text == 'Try the new UI')
    else:
        btn = next(e for e in all_els(h, ui.button) if e.text == 'Back to the old UI')
    h.click(btn)


# ---------------------------------------------------------------- the rail

def test_places_drive_the_tabs_and_goto_marks_the_place(env):
    new_look()

    async def scenario(h):
        assert 'rz-current' in place(h, 'recommend').classes
        press(place(h, 'knowledge'))
        await settle(0.1)
        assert h.state.tabs.value == 'knowledge' and 'Facts' in ' '.join(h.labels('knowledge'))
        h.state.goto('advisor')
        await settle(0.1)
        assert 'rz-current' in place(h, 'advisor').classes and 'rz-current' not in place(h, 'knowledge').classes
        assert place(h, 'advisor').props['aria-current'] == 'page'
        h.state.goto('settings')
        await settle(0.1)
        assert all('rz-current' in b.classes for b in h.state.frame.settings_buttons)
        assert not any('rz-current' in p.classes for p in h.state.frame.places.values())
    env(scenario)


def test_recent_runs_fill_open_and_mark(env):
    new_look()
    for name in ('runA', 'runB'):
        make_run(env.tmp, name)

    async def scenario(h):
        use_page_buttons(h)
        select = await find_runs(h, env.tmp)
        for name in ('runA', 'runB'):
            select.set_value(str(env.tmp / name))
            await wait_for(lambda: h.state.run is not None and h.state.run.job == name, what=name)
        h.state.goto('runs')
        h.state.frame.render_recent()
        rows = all_els(h, marker='rz-pin')
        assert [texts(r)[0] for r in rows] == ['runB', 'runA']
        assert 'rz-current' in rows[0].classes and 'rz-current' not in rows[1].classes
        h.state.goto('recommend')
        press(all_els(h, marker='rz-pin')[1])
        await wait_for(lambda: h.state.run is not None and h.state.run.job == 'runA', what='the recent run')
        assert h.state.tabs.value == 'runs'
        assert settings.get().recent_runs[0] == str(env.tmp / 'runA')
    env(scenario)


def test_the_old_look_keeps_no_recent_runs_until_the_switch(env):
    make_run(env.tmp, 'runA')

    async def scenario(h):
        select = await find_runs(h, env.tmp)
        select.set_value(str(env.tmp / 'runA'))
        await wait_for(lambda: h.state.run is not None, what='the run')
        await settle(0.1)
        assert settings.get().recent_runs == []
        assert not settings.settings_path().exists() or 'recent_runs' not in settings.settings_path().read_text('utf-8')
        with h.state.tabs.client:
            common_switch(h, True)
        assert settings.get().recent_runs == [str(env.tmp / 'runA')]
        assert json.loads(settings.settings_path().read_text('utf-8'))['recent_runs'] == [str(env.tmp / 'runA')]
    env(scenario)


def test_the_header_never_reads_the_run_folder_on_the_page_thread(env):
    new_look()
    make_run(env.tmp, 'runA')
    from rulz_optimizer.ui import runs_page
    threads = []
    real = runs_page.folder_time
    env.monkeypatch.setattr(runs_page, 'folder_time', lambda p: threads.append(threading.get_ident()) or real(p))

    async def scenario(h):
        use_page_buttons(h)
        select = await find_runs(h, env.tmp)
        select.set_value(str(env.tmp / 'runA'))
        await wait_for(lambda: h.state.run is not None, what='the run')
        assert threads and h.loop_thread not in threads
        assert any('ago' in e.text or 'now' in e.text for e in all_els(h, marker='rz-page-sub'))
    env(scenario)


def test_at_most_five_recent_runs(env):
    for i in range(8):
        new_frame.remember_run(f'C:/r{i}')
    new_frame.remember_run('C:/r5')
    assert settings.get().recent_runs == ['C:/r5', 'C:/r7', 'C:/r6', 'C:/r4', 'C:/r3']


def test_the_running_card_shows_a_waiting_question_and_goes_to_it(env):
    new_look()
    gate = Gate(advisor.AdvisorResult('claude', True, 'because', [], 1.0))

    def ask(*args, **kwargs):
        return gate(*args, **kwargs)

    env.monkeypatch.setattr(advisor, 'ask', ask)

    async def scenario(h):
        fr = h.state.frame
        assert not fr._run_card.visible
        h.state.goto('advisor')
        h.field('Your question', ui.textarea, 'advisor').set_value('why?')
        h.click(h.button('Ask', 'advisor'))
        await wait_for(lambda: gate.calls, what='the question')
        h.state.goto('knowledge')
        await wait_for(lambda: fr._run_card.visible, what='the running card')
        assert fr._run_title.text == 'A question to an AI helper' and 'Ask AI' in fr._run_sub.text
        press(fr._run_card)
        assert h.state.tabs.value == 'advisor'
        gate.event.set()
        await wait_for(lambda: not fr._run_card.visible, what='the card to go')
    env(scenario)


@pytest.mark.parametrize('found, up, dot, name, detail', [
    (False, False, '', 'Trainer not found', 'Set its folder in Settings.'),
    (True, False, '', 'RulZ AI Trainer 9.9', 'WebUI not running'),
    (True, True, 'rz-ok-dot', 'RulZ AI Trainer 9.9', 'WebUI running')])
def test_the_trainer_cards_three_states(env, tmp_path, found, up, dot, name, detail):
    if found:
        with_trainer(env, tmp_path)
    env.monkeypatch.setattr(bridge, 'webui_running', lambda *a: up)
    assert new_frame.trainer_status() == (dot, name, detail)


# ---------------------------------------------------------------- the pages

def test_recommend_shows_the_empty_state_until_there_is_a_recommendation(env):
    new_look()

    async def scenario(h):
        box = all_els(h, marker='rz-empty')[0]
        go = next(b for b in all_els(h, ui.button) if b.text == 'Recommend settings'
                  and any('rz-rec-go' in p.classes for p in b.ancestors()))
        assert box.visible and 'rz-primary' in go.classes
        line = all_els(h, marker='rz-page-sub')[0]
        use_page_buttons(h)
        await recommend_ready(h)
        assert not box.visible and '1 images' in line.text
        assert 'rz-primary' not in go.classes, 'one primary button per view: it is Save YAML now'
        inputs, results = all_els(h, marker='rz-rec-inputs')[0], all_els(h, marker='rz-rec-results')[0]
        assert 'Dataset' in texts(inputs) and 'Recommended settings' in texts(results)
        assert 'Export' in texts(results) and 'Recommended settings' not in texts(inputs)
        # another model: the recommendation goes, and the empty state and the red button come back
        select = h.field('Model', ui.select, 'recommend')
        select.set_value(next(k for k in select.options if k != select.value))
        assert box.visible and 'rz-primary' in go.classes
    env(scenario)


def test_the_new_recommend_button_works_and_is_off_during_a_scan(env):
    new_look()

    async def scenario(h):
        go = next(b for b in all_els(h, ui.button) if b.text == 'Recommend settings'
                  and any('rz-rec-go' in p.classes for p in b.ancestors()))
        old = next(b for b in all_els(h, ui.button) if b.text == 'Recommend settings' and b is not go)
        old.disable()
        await settle(0.2)
        assert not go.enabled
        old.enable()
        await settle(0.2)
        h.click(go)
        await wait_for(lambda: h.state.rec is not None, what='the recommendation')
    env(scenario)


def test_runs_header_views_mark_and_find_panel(env):
    new_look()
    run_dir = make_run(env.tmp, 'runA')
    (run_dir / 'samples').mkdir()
    from PIL import Image
    Image.new('RGB', (8, 8)).save(run_dir / 'samples' / 'step000100_00.png')
    make_run(env.tmp, 'runB')  # no samples
    env.monkeypatch.setattr(marks, 'marks_path', lambda: env.tmp / 'marks.json')

    async def scenario(h):
        root = all_els(h, marker='rz-runs')[0]
        assert 'rz-has-run' not in root.classes
        use_page_buttons(h)
        select = await find_runs(h, env.tmp)
        select.set_value(str(run_dir))
        await wait_for(lambda: 'rz-has-run' in root.classes, what='the run')
        title = next(e for e in root.descendants() if 'rz-h1' in e.classes)
        assert title.text == 'runA'
        assert all(any(a is root for a in e.ancestors()) for e in all_els(h, marker='rz-run-only'))
        detail = all_els(h, marker='rz-run-detail')[0]
        tabs = {texts(b)[0]: b for b in all_els(h, marker='rz-view-tab')}
        press(tabs['Samples'])
        assert 'rz-show-samples' in detail.classes and tabs['Samples'].props['aria-pressed'] == 'true'
        # your mark: the header's copy and the old look's copy say the same
        control = next(e for e in all_els(h, marker='rz-mark-row'))
        good = next(b for b in control.descendants() if isinstance(b, ui.button) and b.text == 'Good')
        h.click(good)
        await wait_for(lambda: 'rz-on' in good.classes, what='the mark')
        assert sum('rz-on' in b.classes for b in all_els(h, ui.button) if b.text == 'Good') == 2
        # Find runs opens as a panel, and opening a run closes it
        h.click(next(b for b in all_els(h, ui.button) if b.text == 'Find runs' and 'rz-run-only' in b.classes))
        assert 'rz-find-open' in root.classes
        select.set_value(str(env.tmp / 'runB'))
        await wait_for(lambda: title.text == 'runB', what='the other run')
        assert 'rz-find-open' not in root.classes
        assert not tabs['Samples'].visible and 'rz-show-overview' in detail.classes, 'no empty Samples view'
    env(scenario)


def test_knowledge_lists_its_sections(env):
    new_look()

    async def scenario(h):
        h.state.goto('knowledge')
        await wait_for(lambda: all_els(h, marker='rz-toc-link'), what='the list')
        names = [e.text for e in all_els(h, marker='rz-toc-link')]
        assert 'Sources' in names and 'Where the knowledge is thin' in names
        anchors = {e.props.get('id') for e in all_els(h, marker='rz-anchor')}
        assert {'rz-k-model', 'rz-k-sources', 'rz-k-thin'} <= anchors
        select = h.field('Model', ui.select, 'knowledge')
        select.set_value(list(select.options)[-1])
        assert all_els(h, marker='rz-toc-link')[0].text in select.options[select.value]
    env(scenario)


def test_settings_appearance_follows_the_rails_theme_button(env):
    new_look()

    async def scenario(h):
        toggle = all_els(h, marker='rz-theme-toggle')[0]
        before = h.state.look.light
        h.state.look.toggle()
        assert toggle.value is (not before)
        toggle.set_value(before)
        assert h.state.look.light == before
        with h.state.tabs.client:
            assert h.state.frame.set_zoom(100) == 100
        assert h.state.frame._zoom_label.text == '100%'
        tiles = [texts(t)[0] for t in all_els(h, marker='rz-tile')]
        assert tiles == ['RulZ AI Trainer', 'AI helper', 'Folders', 'Knowledge base', 'Appearance']
    env(scenario)
