"""0.3.0 wiring, the page: pictures, trigger words, notes/tags/favourites and the pickle warning in the detail panel, the
Civitai picture switch in Settings, the notes banner, and the /preview route. NiceGUI user simulation, fake Library."""

from __future__ import annotations

import asyncio
import dataclasses
from typing import Any

from nicegui import ui
from nicegui.testing import user_simulation

from rulz_model_library.ui import app_page, common, library_tab, settings_tab
from test_030_f10_ui import Settings2, Toasts
from test_ui_actions import WIN_KEY, _page, texts
from test_ui_pages import FakeLibrary


@dataclasses.dataclass
class Settings3(Settings2):
    civitai_previews: bool = False


class WiringLibrary(FakeLibrary):
    def __init__(self) -> None:
        super().__init__()
        self._settings = Settings3(roots=list(self._roots))
        self.notes_calls: list[dict[str, Any]] = []
        self.pics: list[dict[str, Any]] = []
        self.hint: dict[str, Any] = {'enabled': False, 'can_download': False, 'queued': False, 'error': '',
                                     'cached': False, 'lookup_again': False}
        self.status: dict[str, Any] = {'state': 'ok', 'read_only': False}
        self.extra_notices: list[dict[str, Any]] = []
        self.restored = 0
        self.previews_removed = 0
        self.requested: list[str] = []
        self.rev = 1

    def view_version(self) -> tuple:
        return (self.rev,)

    def notices(self) -> list[dict[str, Any]]:
        return list(self.extra_notices)

    def preview_list(self, key: str) -> list[dict[str, Any]]:
        return [dict(p) for p in self.pics]

    def preview_hint(self, key: str) -> dict[str, Any]:
        return dict(self.hint)

    def request_preview(self, key: str) -> None:
        self.requested.append(key)

    def notes_status(self) -> dict[str, Any]:
        return dict(self.status)

    def all_tags(self) -> list[str]:
        return ['alpha']

    def restore_notes_backup(self) -> None:
        self.restored += 1
        self.extra_notices = []

    def set_notes(self, key: str, note: str | None = None, tags: list[str] | None = None,
                  favourite: bool | None = None) -> dict[str, Any]:
        self.notes_calls.append({'key': key, 'note': note, 'tags': tags, 'favourite': favourite})
        rec = self.file(key)
        if note is not None:
            rec['note'] = note
        if tags is not None:
            rec['tags'] = tags
        if favourite is not None:
            rec['favourite'] = favourite
        self.rev += 1
        return {}

    def preview_cache_info(self) -> dict[str, int]:
        return {'count': 3, 'bytes': 3_000_000}

    def remove_downloaded_previews(self) -> dict[str, int]:
        self.previews_removed += 1
        return {'removed': 3, 'bytes': 3_000_000, 'failed': 0}


def rec_of(lib: WiringLibrary, **over: Any) -> dict[str, Any]:
    rec = lib.file(WIN_KEY)
    rec.setdefault('notes_ok', True)
    rec.update(over)
    return rec


def click(el: Any) -> None:
    for listener in list(el._event_listeners.values()):
        if listener.type == 'click':
            el._handle_event({'listener_id': listener.id, 'args': {}})


def button(page: Any, text: str = '', icon: str = '') -> Any:
    for el in page.library_tab._detail_box.descendants():
        if isinstance(el, ui.button) and (not text or el.text == text) and (not icon or el.props.get('icon') == icon):
            return el
    raise AssertionError(f'no button {text or icon}')


def all_text(page: Any) -> str:
    return '\n'.join(texts(page.library_tab._detail_box))


async def select(user: Any, lib: WiringLibrary, **over: Any) -> tuple[dict[str, Any], Any]:
    rec_of(lib, **over)
    h = await _page(user, lib)
    tab = h['page'].library_tab
    tab.select_file(WIN_KEY)
    for _ in range(100):  # the picture list arrives off the event loop (audit B14): wait for it
        if tab._pics_cache is not None and tab._pics_cache[0] == tab._pics_want:
            break
        await asyncio.sleep(0.03)
    return h, h['page']


def test_a_dangerous_pickle_shows_a_red_banner_with_its_references_and_the_advice(monkeypatch) -> None:
    async def _run() -> None:
        lib = WiringLibrary()
        pk = {'state': 'checked', 'verdict': 'danger', 'format': 'pickle', 'dangerous': ['os.system'],
              'unknown': ['pkg.Net'], 'expected': [], 'unresolved': 1, 'reduce': 2, 'error': ''}
        async with user_simulation() as user:
            h, page = await select(user, lib, pickle=pk, flags=['unsafe pickle'])
            text = all_text(page)
            assert 'Unsafe pickle file' in text and 'os.system' in text and 'pkg.Net' in text
            assert 'Prefer a .safetensors version.' in text and 'can run code when it is loaded' in text
            assert 'Unsafe pickle' in text  # the badge from FLAG_LABELS
            assert any('rz-banner' in ' '.join(e.classes) and 'err' in e.classes
                       for e in page.library_tab._detail_box.descendants())
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_the_pickle_states_in_words_and_nothing_for_other_files() -> None:
    async def _run() -> None:
        cases = [
            ({'state': 'pending'}, 'not done yet'),
            ({'state': 'not-checked', 'error': 'denied.'}, 'tried again at the next scan'),
            ({'state': 'checked', 'verdict': 'ok', 'format': 'not-pickle'}, 'holds no pickle'),
            ({'state': 'checked', 'verdict': 'warn', 'format': 'pickle', 'unknown': ['x.Y']}, 'unusual code references'),
            ({'state': 'checked', 'verdict': 'unknown', 'format': 'pickle', 'error': 'cut off'}, 'could not be fully'),
        ]
        async with user_simulation() as user:
            lib = WiringLibrary()
            h = await _page(user, lib)
            page = h['page']
            for pk, expect in cases:
                full = {'dangerous': [], 'unknown': [], 'expected': [], 'unresolved': 0, 'error': '', **pk}
                rec_of(lib, pickle=full)
                page.library_tab.selected_key = None
                page.library_tab.select_file(WIN_KEY)
                assert expect in all_text(page), pk
            rec_of(lib, pickle=None)
            page.library_tab.refresh_detail()
            assert 'ickle' not in all_text(page).replace('Unsafe pickle', '')
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_trigger_words_can_be_copied_one_by_one_and_all_together(monkeypatch) -> None:
    async def _run() -> None:
        lib = WiringLibrary()
        copied: list[str] = []
        monkeypatch.setattr(library_tab, 'copy_text', lambda t, done='': copied.append(t))
        civ = dict(lib.file(WIN_KEY).get('civitai') or {})
        civ.update(model='M', version='v1', type='LORA', trained_words=['zqx', 'in the style of zqx'])
        async with user_simulation() as user:
            h, page = await select(user, lib, civitai=civ)
            assert 'Type: LORA' in all_text(page)
            click(button(page, 'zqx'))
            click(button(page, 'Copy all'))
            assert copied == ['zqx', 'zqx, in the style of zqx']
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_the_runs_trigger_word_has_a_copy_button_and_is_not_listed_twice(monkeypatch) -> None:
    async def _run() -> None:
        lib = WiringLibrary()
        copied: list[str] = []
        monkeypatch.setattr(library_tab, 'copy_text', lambda t, done='': copied.append(t))
        run_info = {'job': 'j', 'trigger_word': 'rrr', 'arch': 'x', 'how': 'path'}
        async with user_simulation() as user:
            h, page = await select(user, lib, run=run_info)
            assert all_text(page).count('Trigger word: rrr') == 1
            small = [e for e in page.library_tab._detail_box.descendants()
                     if isinstance(e, ui.button) and not e.text and e.props.get('icon') == 'content_copy']
            assert len(small) == 1
            click(small[0])  # the icon-only copy button beside the run's trigger word
            assert copied == ['rrr']
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_notes_need_a_hash_a_star_tag_and_note_are_saved_through_set_notes() -> None:
    async def _run() -> None:
        lib = WiringLibrary()
        async with user_simulation() as user:
            h, page = await select(user, lib, notes_ok=False)
            assert 'Hash this file to add notes' in all_text(page)
            assert not any(isinstance(e, ui.textarea) for e in page.library_tab._detail_box.descendants())
            rec_of(lib, notes_ok=True, favourite=False, tags=['one'], note='')
            page.library_tab.refresh_detail()
            click(button(page, icon='star_border'))
            await asyncio.sleep(0.4)
            assert lib.notes_calls[-1] == {'key': WIN_KEY, 'note': None, 'tags': None, 'favourite': True}
            click(button(page, 'one'))  # a tag chip removes the tag
            await asyncio.sleep(0.4)
            assert lib.notes_calls[-1]['tags'] == []
            area = next(e for e in page.library_tab._detail_box.descendants() if isinstance(e, ui.textarea))
            area.set_value('hello')
            click(button(page, 'Save note'))
            await asyncio.sleep(0.4)
            assert lib.notes_calls[-1]['note'] == 'hello'
            assert lib.file(WIN_KEY)['note'] == 'hello'
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_saving_an_unchanged_note_writes_nothing() -> None:
    async def _run() -> None:
        lib = WiringLibrary()
        async with user_simulation() as user:
            h, page = await select(user, lib, notes_ok=True, note='same', tags=[], favourite=False)
            click(button(page, 'Save note'))
            await asyncio.sleep(0.3)
            assert lib.notes_calls == []
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_read_only_notes_disable_the_controls_and_say_why() -> None:
    async def _run() -> None:
        lib = WiringLibrary()
        lib.status = {'state': 'damaged', 'read_only': True}
        async with user_simulation() as user:
            h, page = await select(user, lib, notes_ok=True, note='x', tags=['t'], favourite=False)
            assert 'read-only' in all_text(page)
            assert not button(page, 'Save note').enabled and not button(page, icon='star_border').enabled
            assert not next(e for e in page.library_tab._detail_box.descendants()
                            if isinstance(e, ui.textarea)).enabled
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_a_mature_picture_is_blurred_until_shown(monkeypatch) -> None:
    async def _run() -> None:
        lib = WiringLibrary()
        lib.pics = [{'n': 0, 'source': 'civitai', 'mature': True, 'rev': 5}]
        async with user_simulation() as user:
            h, page = await select(user, lib)
            imgs = [e for e in page.library_tab._detail_box.descendants() if isinstance(e, ui.image)]
            assert len(imgs) == 1 and 'blur' in str(imgs[0]._style)
            assert imgs[0].source == '/preview/0?key=' + common.preview_url(WIN_KEY, 0, 5).split('key=')[1]
            assert 'Picture from Civitai' in all_text(page)
            click(button(page, 'Show'))
            imgs = [e for e in page.library_tab._detail_box.descendants() if isinstance(e, ui.image)]
            assert 'blur' not in str(imgs[0]._style)
            assert button(page, 'Hide')
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_thumbnails_and_the_look_up_again_and_download_buttons() -> None:
    async def _run() -> None:
        lib = WiringLibrary()
        lib.pics = [{'n': i, 'source': 'run', 'mature': False, 'rev': 1} for i in range(4)]
        lib.hint.update(lookup_again=True, can_download=True, queued=False, error='no good')
        async with user_simulation() as user:
            h, page = await select(user, lib)
            imgs = [e for e in page.library_tab._detail_box.descendants() if isinstance(e, ui.image)]
            assert len(imgs) == 4  # one main picture and three thumbnails
            assert button(page, 'Look up again to get a preview')
            click(button(page, 'Download the Civitai picture'))
            await asyncio.sleep(0.3)
            assert lib.requested == [WIN_KEY]
            assert 'could not be downloaded: no good' in all_text(page)
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_no_picture_and_no_hint_leaves_the_panel_as_before() -> None:
    async def _run() -> None:
        lib = WiringLibrary()
        async with user_simulation() as user:
            h, page = await select(user, lib)
            assert not [e for e in page.library_tab._detail_box.descendants() if isinstance(e, ui.image)]
            assert button(page, 'Look up on Civitai')
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_the_settings_switch_saves_and_the_remove_button_asks_first(monkeypatch) -> None:
    async def _run() -> None:
        lib = WiringLibrary()
        toasts = Toasts(monkeypatch, settings_tab)
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].settings_tab
            sw = tab._civitai_previews_switch
            assert sw.text == 'Download Civitai preview pictures' and sw.value is False
            sw.set_value(True)
            await asyncio.sleep(0.4)
            assert ('save_settings' in [c[0] for c in lib.calls]) and lib.settings().civitai_previews is True
            click(tab._remove_previews_button)
            await asyncio.sleep(0.4)
            assert lib.previews_removed == 0  # a dialog asks first
            dialog_text = '\n'.join(e.text for e in user.client.layout.descendants() if isinstance(e, ui.label))
            assert '3 pictures' in dialog_text
            dialogs = [e for e in user.client.layout.descendants() if isinstance(e, ui.dialog)]
            confirm = next(e for d in dialogs for e in d.descendants() if isinstance(e, ui.button) and e.text == 'Remove')
            click(confirm)
            await asyncio.sleep(0.4)
            assert lib.previews_removed == 1 and toasts.ok[-1] == 'Removed 3 pictures.'
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_the_notes_problem_banner_offers_the_backup_only_when_it_is_clean(monkeypatch) -> None:
    async def _run() -> None:
        lib = WiringLibrary()
        lib.extra_notices = [{'id': 'notes-problem', 'kind': 'warn', 'state': 'damaged', 'detail': 'The notes file is damaged.',
                              'backup_ok': True}]
        Toasts(monkeypatch, app_page)
        async with user_simulation() as user:
            h = await _page(user, lib)
            page = h['page']
            page._render_notices()
            labels = [e.text for e in user.client.layout.descendants() if isinstance(e, ui.label)]
            assert any('read-only until this is fixed' in t for t in labels)
            use = next(e for e in user.client.layout.descendants() if isinstance(e, ui.button) and e.text == 'Use the backup')
            click(use)
            await asyncio.sleep(0.4)
            assert lib.restored == 1
            lib.extra_notices = [{'id': 'notes-problem', 'kind': 'warn', 'state': 'damaged', 'detail': 'x',
                                  'backup_ok': False}]
            page._render_notices()
            assert not [e for e in user.client.layout.descendants() if isinstance(e, ui.button) and e.text == 'Use the backup']
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_the_preview_route_serves_only_what_the_library_names(tmp_path) -> None:
    pic = tmp_path / 'p.png'
    pic.write_bytes(b'\x89PNG\r\n\x1a\n' + bytes(20))

    class L:
        def preview_file(self, key: str, n: int) -> Any:
            return (str(pic), 'image/png') if (key, n) == ('k', 0) else None

    ok = app_page.preview_response(L(), 'k', 0)
    assert ok.status_code == 200 and ok.media_type == 'image/png'
    assert ok.headers['x-content-type-options'] == 'nosniff' and 'private' in ok.headers['cache-control']
    assert app_page.preview_response(L(), 'k', 1).status_code == 404
    assert app_page.preview_response(L(), '../x', 0).status_code == 404

    class Broken:
        def preview_file(self, key: str, n: int) -> Any:
            raise RuntimeError('boom')

    assert app_page.preview_response(Broken(), 'k', 0).status_code == 404


def test_the_preview_url_quotes_the_key_and_the_pickle_and_flag_labels_exist() -> None:
    url = common.preview_url(r'win:C:\a b&c\x.pt', 2, 7)
    assert url.startswith('/preview/2?key=') and '&c' not in url.split('key=')[1].split('&r=')[0] and url.endswith('&r=7')
    assert common.flag_label('unsafe pickle') == 'Unsafe pickle' and common.flag_tone('unsafe pickle') == 'rz-danger'
    tone, tip = common.pickle_icon({'state': 'checked', 'verdict': 'danger', 'dangerous': ['os.system']})
    assert tone == 'rz-err' and tip


def test_a_click_on_a_picture_opens_one_large_view_that_is_made_only_then() -> None:
    async def _run() -> None:
        lib = WiringLibrary()
        lib.pics = [{'n': 0, 'source': 'local', 'mature': False, 'rev': 1}]
        async with user_simulation() as user:
            h, page = await select(user, lib)
            tab = page.library_tab
            assert tab._big_dialog is None  # nothing is added to the page until a picture is opened
            img = next(e for e in tab._detail_box.descendants() if isinstance(e, ui.image))
            for listener in list(img._event_listeners.values()):
                if listener.type == 'click':
                    img._handle_event({'listener_id': listener.id, 'args': {}})
            assert tab._big_dialog is not None and tab._big_dialog.value is True
            assert [e for e in tab._big_box.descendants() if isinstance(e, ui.image)]
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())
