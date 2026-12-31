"""The new look (1.14.0 preview): the setting and the switch, the rail (places, pinned repos, the Activity card and
panel, the download folder's meter), the page headers of My Hub, a repo and vast.ai, page size, and that the old look
is unchanged.

The pages are built in a NiceGUI ``Client`` without a browser, with the helpers of the 2026-12-13 UI audit tests."""

from __future__ import annotations

import asyncio
import hashlib
import json
from types import SimpleNamespace

from nicegui import Client, ui

from rulz_hf_manager import config, hub, vast
from rulz_hf_manager.jobs import Job
from rulz_hf_manager.ui import common, dashboard, settings_page, theme, vast_page
from rulz_hf_manager.ui.new import frame as new_frame
from rulz_hf_manager.ui.new import style
from test_audit_1213_ui import Browse, Hub, Page, fresh_settings, fresh_warnings, repo_rows  # noqa: F401 (fixtures)

OLD_CSS_SHA256 = '7105577bf2fab366a26ca4e23f30d4e195fbdba870d67464bf5819e12327d005'  # theme.CSS of 1.13.0


def new_look() -> None:
    config.get().ui = 'new'


def texts(page) -> list[str]:
    return [e.text for e in page.find(ui.label)]


def with_class(page, name: str) -> list:
    return page.find(ui.element, lambda e: name in e.classes)


class Reloads:
    """Stands in for ``ui.navigate.reload`` and the confirm dialog of ``switch_look``."""

    def __init__(self, monkeypatch, answer: bool = True) -> None:
        self.count = 0
        self.asked: list = []
        self.answer = answer
        monkeypatch.setattr(ui.navigate, 'reload', self.reload)

        async def confirm(title, message='', **kw):
            self.asked.append((title, message, kw.get('ok_label')))
            return self.answer
        monkeypatch.setattr(common, 'confirm', confirm)

    def reload(self) -> None:
        self.count += 1


# ---------------------------------------------------------------- the setting

def test_the_look_is_old_unless_new_is_saved(tmp_path):
    s = config.Settings()
    assert s.ui == 'old'
    config.save()
    assert 'ui' not in json.loads(config.settings_path().read_text(encoding='utf-8'))  # the old look is not written
    config.get().ui = 'new'
    config.save()
    assert json.loads(config.settings_path().read_text(encoding='utf-8'))['ui'] == 'new'


def test_an_unknown_look_in_the_file_falls_back_to_the_old_one(monkeypatch, tmp_path):
    path = tmp_path / 'settings.json'
    for value, expect in (('new', 'new'), ('fancy', 'old'), (3, 'old')):
        path.write_text(json.dumps({'ui': value}), encoding='utf-8')
        monkeypatch.setattr(config, '_settings', None)
        assert config.get().ui == expect


# ---------------------------------------------------------------- the stylesheets

def test_every_rule_of_the_new_look_is_scoped_to_it() -> None:
    """The new look's stylesheet can never change the old look: each selector names body.rz-new."""
    css = style.css()
    depth = 0
    selectors: list[str] = []
    buf = ''
    for ch in css:
        if ch == '{':
            if not buf.strip().startswith('@'):
                selectors.append(buf.strip())
            depth += 1
            buf = ''
        elif ch == '}':
            depth -= 1
            buf = ''
        elif ch == ';' and depth:
            buf = ''
        else:
            buf += ch
    rules = [s for s in selectors if s and not s.startswith('/*')]
    assert rules
    for sel in rules:
        sel = sel.split('*/')[-1].strip()
        for part in sel.split(','):
            assert 'rz-new' in part, part


def test_the_old_looks_stylesheet_is_the_one_of_1_13_0() -> None:
    # One fix since, in 1.17.0: the colour of the row under the mouse hid the row's text. And one change of look, the
    # owner's (30 December 2026): the table head is in sentence case. Everything else is as it was.
    start = theme.CSS.index('/* Quasar draws the row under the mouse')
    end = theme.CSS.index('.q-table tbody tr.selected > td:after')
    fixed = theme.CSS[start:end]
    assert fixed.count('{') == 2 and all('tr:not(.q-tr--no-hover):hover > td:not(.q-td--no-hover)' in line
                                         for line in fixed.splitlines() if '{' in line)
    before = '.q-table tbody tr:not(.q-tr--no-hover):hover > td:not(.q-td--no-hover):before ' \
             '{ background: var(--rz-hover); }\n'
    css = theme.CSS[:start] + before + theme.CSS[end:]
    head = 'font-weight: 600; font-size: 11px; color: var(--rz-muted);'
    assert css.count(head) == 1
    css = css.replace(head, 'font-weight: 600; font-size: 11px; text-transform: uppercase; letter-spacing: .08em; '
                            'color: var(--rz-muted);')
    assert hashlib.sha256(css.encode('utf-8')).hexdigest() == OLD_CSS_SHA256


def test_page_size_script_keeps_the_size_per_browser_between_75_and_110() -> None:
    js = style.head_html()
    assert "'rulz-hf-manager.zoom'" in js
    assert 'MIN = 75, MAX = 110, STEP = 5, DEF = 90' in js
    assert 'localStorage.removeItem(KEY)' in js  # 90% is not stored


# ---------------------------------------------------------------- switching

def test_the_old_look_is_the_default_and_has_try_the_new_ui(monkeypatch):
    page = Hub(monkeypatch, repo_rows())

    async def main():
        await page.open_hub()
        assert page.button('Try the new UI') is not None
        assert not with_class(page, 'rz-rail')
    asyncio.run(main())


def test_try_the_new_ui_saves_the_look_and_reloads_the_same_page(monkeypatch):
    page = Hub(monkeypatch, repo_rows())
    reloads = Reloads(monkeypatch)

    async def main():
        await page.open_hub()
        await page.press(page.button('Try the new UI'))
        assert config.get().ui == 'new'
        assert json.loads(config.settings_path().read_text(encoding='utf-8'))['ui'] == 'new'
        assert reloads.count == 1 and reloads.asked == []
    asyncio.run(main())


def test_back_to_the_old_ui_from_settings(monkeypatch):
    new_look()
    page = Page(monkeypatch, '/t-settings-new')
    reloads = Reloads(monkeypatch)

    async def main():
        await page.open(settings_page.settings_page)
        assert 'Page size' in texts(page)
        await page.press(page.button('Back to the old UI'))
        assert config.get().ui == 'old'
        assert 'ui' not in json.loads(config.settings_path().read_text(encoding='utf-8'))
        assert reloads.count == 1
    asyncio.run(main())


def test_a_failed_save_keeps_the_look_and_does_not_reload(monkeypatch):
    page = Hub(monkeypatch, repo_rows())
    reloads = Reloads(monkeypatch)
    errors: list = []
    monkeypatch.setattr(common, 'notify_error', lambda e, prefix='': errors.append(prefix + str(e)))

    def fail():
        raise OSError('disk full')
    monkeypatch.setattr(config, 'save', fail)

    async def main():
        await page.open_hub()
        await page.press(page.button('Try the new UI'))
        assert config.get().ui == 'old'
        assert reloads.count == 0 and errors == ['Could not save the look: disk full']
    asyncio.run(main())


def test_switching_asks_first_when_the_page_has_work_a_reload_stops(monkeypatch):
    reloads = Reloads(monkeypatch, answer=False)

    async def main():
        with Client(ui.page('/t-busy')):
            common.on_switch_busy(lambda: 'An upload is running.')
            common.on_switch_busy(lambda: '')  # nothing to say: not shown
            await common.switch_look(True)
            assert len(reloads.asked) == 1
            title, message, ok = reloads.asked[0]
            assert title == 'Switch the look now?' and message.startswith('An upload is running.') \
                and ok == 'Switch anyway'
            assert reloads.count == 0 and config.get().ui == 'old'  # "Cancel": nothing changes
            reloads.answer = True
            await common.switch_look(True)
            assert reloads.count == 1 and config.get().ui == 'new'
    asyncio.run(main())


def test_my_hub_keeps_its_type_and_filter_over_the_switch(monkeypatch):
    page = Hub(monkeypatch, repo_rows())
    Reloads(monkeypatch)
    monkeypatch.setattr(dashboard, '_carry', {})

    async def main():
        await page.open_hub()
        page.find(ui.toggle)[0].value = 'model'
        page.find(ui.input, lambda e: e.props.get('placeholder') == 'Filter by name...')[0].value = 'm1'
        await page.press(page.button('Try the new UI'))
        assert dashboard._carry == {'kind': 'model', 'filter': 'm1'}
        again = Hub(monkeypatch, repo_rows())
        await again.open_hub()
        assert again.find(ui.toggle)[0].value == 'model'
        assert again.find(ui.input, lambda e: e.props.get('placeholder') == 'Filter by name...')[0].value == 'm1'
        assert dashboard._carry == {}  # once only
        assert with_class(again, 'rz-rail')
    asyncio.run(main())


def test_the_vast_page_asks_first_while_a_command_runs(monkeypatch):
    from test_vast_183 import PageHarness
    new_look()
    monkeypatch.setattr(hub, 'whoami', lambda force=False: None)
    config.get().look_chosen = True
    harness = PageHarness(monkeypatch)
    reloads = Reloads(monkeypatch, answer=False)
    vast.save_attached(vast.Conn(host='1.1.1.1', port=40001, route='direct', instance_id=111, label='A 111 - RTX'))

    async def main():
        await harness.open('/t-vast-busy')
        await harness.enter('sleep 60')
        with harness.client:
            await common.switch_look(False)
        assert reloads.asked and 'command prompt' in reloads.asked[0][1]
        assert reloads.count == 0 and config.get().ui == 'new'
    asyncio.run(main())


# ---------------------------------------------------------------- the rail

def test_the_rail_has_two_places_and_marks_the_current_one(monkeypatch):
    new_look()
    page = Hub(monkeypatch, repo_rows())

    async def main():
        await page.open_hub()
        places = page.find(ui.link, lambda e: 'rz-place' in e.classes)
        assert [p.props.get('href') for p in places] == ['/', '/vast']
        assert ['rz-current' in p.classes for p in places] == [True, False]
        assert places[0].props.get('aria-current') == 'page'
        assert page.button('Try the new UI') is None
    asyncio.run(main())


def test_pinned_are_the_favourites_then_five_recent_others():
    s = config.Settings()
    s.favorites = [{'kind': 'model', 'id': 'a/fav'}, {'kind': 'nonsense', 'id': 'x/y'}]
    s.recent = [{'kind': 'model', 'id': 'a/fav'}] + [{'kind': 'dataset', 'id': f'a/r{i}'} for i in range(8)]
    items = new_frame.pinned_items(s)
    assert items[0] == ('fav', {'kind': 'model', 'id': 'a/fav'})
    assert [it['id'] for k, it in items[1:]] == ['a/r0', 'a/r1', 'a/r2', 'a/r3', 'a/r4']
    assert all(k == 'recent' for k, _ in items[1:])


def test_a_repo_page_marks_its_pinned_repo_and_keeps_my_hub_current(monkeypatch):
    new_look()
    config.get().favorites = [{'kind': 'model', 'id': 'u/r'}, {'kind': 'model', 'id': 'u/other'}]
    page = Browse(monkeypatch, [hub.Entry('a.bin', False, size=10, raw=object())])

    async def main():
        await page.open_browser()
        pins = page.find(ui.link, lambda e: 'rz-pin' in e.classes)
        assert ['rz-current' in p.classes for p in pins] == [True, False]
        hub_place = page.find(ui.link, lambda e: 'rz-place' in e.classes)[0]
        assert 'rz-current' in hub_place.classes
        assert page.find(ui.link, lambda e: 'rz-back' in e.classes)  # back to My Hub
    asyncio.run(main())


def _frame_of(page) -> new_frame.NewFrame:
    tick = next(cb for cb in page.repeating if getattr(cb, '__name__', '') == 'tick')
    return tick.__self__


def test_the_activity_card_shows_one_job_or_how_many_run(monkeypatch):
    new_look()
    page = Hub(monkeypatch, repo_rows())
    one = Job(1, 'Uploading 2 files', status='running', progress=0.25, message='1 GB of 4 GB')
    two = Job(2, 'Downloading x', status='running', progress=None)
    monkeypatch.setattr(common.manager, 'jobs', [])

    async def main():
        await page.open_hub()
        fr = _frame_of(page)
        with page.client:
            fr.tick()
        assert not fr._run_card.visible  # nothing runs: no card
        monkeypatch.setattr(common.manager, 'jobs', [one])
        common.manager.version += 1
        with page.client:
            fr.tick()
        assert fr._run_card.visible and fr._run_title.text == 'Uploading 2 files'
        assert fr._run_sub.text == '1 GB of 4 GB' and fr._run_bar.value == 0.25
        monkeypatch.setattr(common.manager, 'jobs', [one, two])
        common.manager.version += 1
        with page.client:
            fr.tick()
        assert fr._run_title.text == '2 running'
        assert fr._run_sub.text.startswith('Downloading x')
        assert 'indeterminate' in fr._run_bar.props
    asyncio.run(main())


def test_the_activity_panel_opens_from_the_card_and_closes_on_escape(monkeypatch):
    new_look()
    page = Hub(monkeypatch, repo_rows())
    monkeypatch.setattr(common.manager, 'jobs', [Job(1, 'Uploading', status='running', progress=0.5)])

    async def main():
        await page.open_hub()
        fr = _frame_of(page)
        assert not fr._panel.visible  # it never opens by itself
        await page.send(fr._run_card, 'click')
        assert fr._panel.visible
        keyboard = page.find(ui.keyboard)[0]
        assert 'button' not in keyboard._props.get('ignore', [])  # Esc works while the card has focus
        esc = SimpleNamespace(action=SimpleNamespace(keydown=True), key=SimpleNamespace(escape=True))
        with page.client:
            fr._on_key(esc)
        assert not fr._panel.visible and common.esc_was_used(page.client)  # what lies under it stays open
        page.client.rz_esc_used -= 1
        with page.client:
            fr._on_key(esc)
        assert not common.esc_was_used(page.client)
    asyncio.run(main())


def test_the_meter_reads_the_download_folders_drive(monkeypatch, tmp_path):
    config.get().download_dir = str(tmp_path / 'not' / 'made' / 'yet')
    free, total = new_frame.download_space()
    assert 0 < free <= total


def test_the_open_box_opens_what_is_typed(monkeypatch):
    new_look()
    page = Hub(monkeypatch, repo_rows())
    opened: list = []
    monkeypatch.setattr(common, 'open_location', lambda text: opened.append(text))

    async def main():
        await page.open_hub()
        box = page.find(ui.input, lambda e: e.props.get('placeholder') == 'Open a repo')[0]
        assert box.props.get('aria-label')
        box.value = 'rulz-lab/base-model'
        await page.send(box, 'keydown.enter')
    asyncio.run(main())
    assert opened == ['rulz-lab/base-model']


# ---------------------------------------------------------------- the pages

def test_my_hub_has_a_header_with_totals_and_type_chips_with_counts(monkeypatch):
    new_look()
    rows = repo_rows() + [hub.RepoRow('dataset', 'me/d0', size=50)]
    page = Hub(monkeypatch, rows)

    async def main():
        await page.open_hub()
        assert 'My Hub' in texts(page)
        totals = [t for t in texts(page) if t.startswith('4 models')]
        assert totals and '1 dataset' in totals[0]
        toggle = page.find(ui.toggle)[0]
        assert 'rz-type-chips' in toggle.classes
        assert toggle.options['model'] == 'Models 4' and toggle.options['dataset'] == 'Datasets 1'
        assert toggle.options['all'] == 'All 5'
        assert not [e for e in page.find(ui.label) if e.text.startswith('0 ')]  # no type tiles
    asyncio.run(main())


def test_the_repo_toolbar_shows_the_ticked_actions_only_while_files_are_ticked(monkeypatch):
    new_look()
    entries = [hub.Entry(f'f{i}.bin', False, size=10, raw=object()) for i in range(3)]
    page = Browse(monkeypatch, entries)

    async def main():
        await page.open_browser()
        group = with_class(page, 'rz-sel-group')[0]
        assert not group.visible
        await page.send(page.table, 'selection', {'added': True, 'keys': ['f0.bin', 'f1.bin']})
        assert group.visible
        assert '2 ticked' in [e.text for e in group.descendants() if isinstance(e, ui.label)]
        inside = {e.text for e in group.descendants() if isinstance(e, ui.button)}
        assert {'Rename', 'Move', 'Copy', 'Delete'} <= inside
        assert page.button('Upload') not in group.descendants()
    asyncio.run(main())


def test_vast_opens_on_connection_without_an_instance_and_on_send_with_one(monkeypatch):
    from test_vast_183 import PageHarness
    new_look()
    monkeypatch.setattr(hub, 'whoami', lambda force=False: None)
    config.get().look_chosen = True

    async def main():
        harness = PageHarness(monkeypatch)
        await harness.open('/t-vast-tabs-1')
        panels = harness.find(ui.tab_panels)[0]
        assert panels.value == 'connection'
        names = [e.text for e in harness.find(ui.label) if e.text in ('Send', 'Command prompt', 'Connection')]
        assert names[:3] == ['Send', 'Command prompt', 'Connection']
        vast.save_attached(vast.Conn(host='1.1.1.1', port=40001, route='direct', instance_id=111, label='A 111'))
        again = PageHarness(monkeypatch)
        await again.open('/t-vast-tabs-2')
        assert again.find(ui.tab_panels)[0].value == 'send'
    asyncio.run(main())


def test_page_size_is_clamped_to_75_to_110_in_steps_of_5(monkeypatch):
    new_look()
    page = Page(monkeypatch, '/t-settings-zoom')
    sent: list = []
    monkeypatch.setattr(ui, 'run_javascript', lambda code, **kw: sent.append(code))

    async def main():
        await page.open(settings_page.settings_page)
        fr = next(cb for cb in page.repeating if getattr(cb, '__name__', '') == 'tick').__self__
        with page.client:
            for size, expect in ((200, 110), (10, 75), (92, 90), ('x', None)):
                sent.clear()
                fr.set_zoom(size)
                if expect is None:
                    assert sent == []
                else:
                    assert sent == [f'window.rzSetZoom && window.rzSetZoom({expect})']
                    assert fr._zoom_label.text == f'{expect}%'
    asyncio.run(main())
