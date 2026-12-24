"""0.6.0 in the page: the Space tab, the re-check in Problems (Hash again, Accept the new contents), the detail panel line,
the Settings section and the progress strip. NiceGUI user simulation, fake Library."""
from __future__ import annotations

import asyncio
import dataclasses
import threading
from typing import Any

from nicegui import ui
from nicegui.testing import user_simulation

from rulz_model_library.ui import common, library_tab, problems_tab, settings_tab, space_tab
from test_030_f10_ui import Toasts
from test_030_wiring_ui import Settings3, click
from test_ui_actions import WIN_KEY, _page, texts
from test_ui_pages import FakeLibrary

SPACE = {
    'total': {'files': 3, 'bytes': 6 * 1024 ** 3},
    'by_source': [{'root_id': 'a', 'label': 'ComfyUI models', 'side': 'wsl', 'files': 2, 'bytes': 5 * 1024 ** 3},
                  {'root_id': 'b', 'label': 'LLM models', 'side': 'win', 'files': 1, 'bytes': 1024 ** 3}],
    'by_kind': [{'kind': 'checkpoint', 'files': 1, 'bytes': 4 * 1024 ** 3},
                {'kind': 'lora', 'files': 2, 'bytes': 2 * 1024 ** 3}],
    'by_base': [{'base_model': '', 'files': 2, 'bytes': 5 * 1024 ** 3}, {'base_model': 'SDXL', 'files': 1, 'bytes': 1024 ** 3}],
    'biggest': [{'key': WIN_KEY, 'name': 'huge.safetensors', 'side': 'win', 'path': r'C:\x\huge.safetensors',
                 'kind': 'checkpoint', 'size': 4 * 1024 ** 3}],
    'duplicates': {'bytes': 1024 ** 3, 'groups': 1,
                   'top': [{'sha256': 'a' * 64, 'name': 'twin.safetensors', 'count': 2, 'wasted': 1024 ** 3}]},
    'holding': {'bytes': 2 * 1024 ** 3, 'entries': 2},
}

CHANGED = {'state': 'changed', 'checked_at': 1733100000.0, 'expected': 'a' * 64, 'found': 'b' * 64, 'error': None}


@dataclasses.dataclass
class Settings4(Settings3):
    verify_days: int = 0
    verify_budget_gb: int = 200


class Lib60(FakeLibrary):
    def __init__(self) -> None:
        super().__init__()
        self._settings = Settings4(roots=list(self._roots))
        self.space_data: dict[str, Any] = SPACE
        self.space_threads: list[int] = []
        self.space_calls = 0
        self.rev = 1
        self.vstatus: dict[str, Any] = {'running': False, 'done': 0, 'total': 0, 'bytes_done': 0, 'bytes_total': 0,
                                        'last': None, 'next_due': None}
        self.verify_calls: list[Any] = []
        self.start_result: Any = 2
        self.start_error = ''
        self.accept_result: dict[str, Any] = {'ok': True, 'notes': 'copied', 'message': 'The new contents are now '
                                              "this file's checksum. Notes, tags and favourite were copied."}

    def view_version(self) -> tuple:
        return (self.rev,)

    def space(self) -> dict[str, Any]:
        self.space_calls += 1
        self.space_threads.append(threading.get_ident())
        return self.space_data

    def verify_status(self) -> dict[str, Any]:
        return dict(self.vstatus)

    def start_verify(self) -> int:
        self.verify_calls.append('start')
        if self.start_error:
            raise ValueError(self.start_error)
        return self.start_result

    def verify_again(self, key: str) -> bool:
        self.verify_calls.append(('again', key))
        return True

    def accept_new_contents(self, key: str) -> dict[str, Any]:
        self.verify_calls.append(('accept', key))
        return dict(self.accept_result)

    def make_changed(self) -> None:
        rec = self.file(WIN_KEY)
        rec['hash_state'] = 'done'
        rec['sha256'] = 'a' * 64
        rec['flags'] = ['changed on disk']
        rec['verify'] = dict(CHANGED)


def labels(el: Any) -> str:
    return '\n'.join(texts(el))


def all_buttons(el: Any) -> list[Any]:
    return [e for e in el.descendants() if isinstance(e, ui.button)]


def find_button(el: Any, text: str) -> Any:
    for b in all_buttons(el):
        if b.text == text:
            return b
    raise AssertionError('no button ' + text)


# ---------------------------------------------------------------- the Space tab

def test_the_space_tab_sits_between_problems_and_holding_with_the_pie_icon() -> None:
    async def _run() -> None:
        async with user_simulation() as user:
            h = await _page(user, Lib60())
            tabs = [e for e in h['page'].tabs.descendants() if isinstance(e, ui.tab)]
            names = [t.props.get('name') for t in tabs]
            assert names == ['library', 'duplicates', 'problems', 'space', 'holding', 'settings']
            space = tabs[names.index('space')]
            assert space.props.get('label') == 'Space' and space.props.get('icon') == 'pie_chart'
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_opening_the_space_tab_reads_space_off_the_ui_loop_and_draws_it() -> None:
    async def _run() -> None:
        lib = Lib60()
        async with user_simulation() as user:
            h = await _page(user, lib)
            page = h['page']
            assert lib.space_calls == 0  # nothing is worked out until the tab is opened
            page.tabs.set_value('space')
            for _ in range(100):
                if lib.space_calls and page.space_tab.data is not None:
                    break
                await asyncio.sleep(0.03)
            assert lib.space_calls == 1 and lib.space_threads[0] != threading.get_ident()
            text = labels(page.space_tab._box)
            assert '3 files · 6.0 GB in total' in labels(page.space_tab._summary.parent_slot.parent)
            for want in ('By source', 'By kind', 'By base model', 'ComfyUI models', 'WSL', 'Windows', 'Checkpoint', 'LoRA',
                         'Unknown', 'SDXL', 'huge.safetensors', 'The 1 biggest file', 'twin.safetensors', '2 copies',
                         '1.0 GB extra', '83%', '17%', '1 file'):
                assert want in text, want
            assert '2 held entries: Empty all would free 2.0 GB' in text
            assert {b.text for b in all_buttons(page.space_tab._box)} == {'Open the Duplicates tab', 'Open the Holding tab'}
            # an unchanged view does not read it again; a changed one does
            page.space_tab.refresh()
            await asyncio.sleep(0.2)
            assert lib.space_calls == 1
            lib.rev += 1
            page.space_tab.refresh()
            for _ in range(100):
                if lib.space_calls == 2:
                    break
                await asyncio.sleep(0.03)
            assert lib.space_calls == 2
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_a_biggest_file_opens_in_the_library_and_the_links_switch_tabs() -> None:
    async def _run() -> None:
        lib = Lib60()
        async with user_simulation() as user:
            h = await _page(user, lib)
            page = h['page']
            page.tabs.set_value('space')
            for _ in range(100):
                if page.space_tab.data is not None:
                    break
                await asyncio.sleep(0.03)
            click(find_button(page.space_tab._box, 'Open the Duplicates tab'))
            assert page.tabs.value == 'duplicates'
            page.tabs.set_value('space')
            click(find_button(page.space_tab._box, 'Open the Holding tab'))
            assert page.tabs.value == 'holding'
            page.tabs.set_value('space')
            link = next(e for e in page.space_tab._box.descendants()
                        if isinstance(e, ui.label) and e.text == 'huge.safetensors')
            for listener in list(link._event_listeners.values()):
                if listener.type == 'click':
                    link._handle_event({'listener_id': listener.id, 'args': {}})
            assert page.tabs.value == 'library' and page.library_tab.selected_key == WIN_KEY
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_an_empty_library_says_so_and_a_library_without_space_does_not_break_the_page() -> None:
    async def _run() -> None:
        lib = Lib60()
        lib.space_data = {'total': {'files': 0, 'bytes': 0}, 'by_source': [], 'by_kind': [], 'by_base': [],
                          'biggest': [], 'duplicates': {'bytes': 0, 'groups': 0, 'top': []},
                          'holding': {'bytes': 0, 'entries': 0}}
        async with user_simulation() as user:
            h = await _page(user, lib)
            page = h['page']
            page.tabs.set_value('space')
            for _ in range(100):
                if page.space_tab.data is not None:
                    break
                await asyncio.sleep(0.03)
            text = labels(page.space_tab._box)
            assert 'No files are listed yet.' in text and 'Nothing in the holding folder would be freed.' in text
            h['client'].__exit__(None, None, None)
        async with user_simulation() as user:  # an older Library without space(): the tab stays as it was built
            h = await _page(user, FakeLibrary())
            h['page'].tabs.set_value('space')
            await asyncio.sleep(0.1)
            assert h['page'].space_tab.data is None
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_space_helpers():
    assert space_tab.share(50, 200) == 0.25 and space_tab.share(5, 0) == 0.0 and space_tab.share(500, 200) == 1.0
    assert space_tab.percent_text(0.0) == '0%' and space_tab.percent_text(0.004) == '<1%'
    assert space_tab.percent_text(0.5) == '50%' and space_tab.base_label('') == 'Unknown' and space_tab.base_label('X') == 'X'


# ---------------------------------------------------------------- Problems and the detail panel

def test_the_flag_has_a_label_and_the_danger_tone():
    assert common.flag_label('changed on disk') == 'Changed on disk'
    assert common.flag_tone('changed on disk') == 'rz-danger'


def test_a_changed_file_in_problems_offers_hash_again_and_accept(monkeypatch) -> None:
    async def _run() -> None:
        lib = Lib60()
        lib.make_changed()
        toasts = Toasts(monkeypatch, problems_tab)
        async with user_simulation() as user:
            h = await _page(user, lib)
            page = h['page']
            page.tabs.set_value('problems')
            box = page.problems_tab._list_box
            text = labels(box)
            assert 'Changed on disk' in text and 'Repair from a healthy copy moves this file to Holding' in text
            assert 'Accept keeps this file as it is and stores its new hash' in text
            click(find_button(box, 'Hash again'))
            await asyncio.sleep(0.2)
            assert lib.verify_calls == [('again', WIN_KEY)] and toasts.ok
            # Accept needs a confirm that says what happens
            click(find_button(box, 'Accept the new contents'))
            await asyncio.sleep(0.1)
            dialog_text = labels(page.problems_tab._accept_dialog)
            assert 'copied to the new one when it has none' in dialog_text and 'does not repair, move or delete the file' in dialog_text
            assert lib.verify_calls == [('again', WIN_KEY)]  # nothing yet
            click(find_button(page.problems_tab._accept_dialog, 'Cancel'))
            await asyncio.sleep(0.1)
            assert lib.verify_calls == [('again', WIN_KEY)]
            click(find_button(box, 'Accept the new contents'))
            await asyncio.sleep(0.1)
            click(next(b for b in all_buttons(page.problems_tab._accept_dialog) if b.text == 'Accept the new contents'))
            await asyncio.sleep(0.3)
            assert lib.verify_calls[-1] == ('accept', WIN_KEY)
            assert any('copied' in t for t in toasts.ok)
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_accept_and_hash_again_say_why_when_refused(monkeypatch) -> None:
    async def _run() -> None:
        lib = Lib60()
        lib.make_changed()
        lib.verify_again = lambda key: (_ for _ in ()).throw(ValueError('A file action is running.'))
        lib.accept_new_contents = lambda key: (_ for _ in ()).throw(ValueError('This file has no changed contents to accept.'))
        toasts = Toasts(monkeypatch, problems_tab)
        async with user_simulation() as user:
            h = await _page(user, lib)
            page = h['page']
            page.tabs.set_value('problems')
            await page.problems_tab._hash_again(WIN_KEY)
            await page.problems_tab._accept(WIN_KEY)
            assert toasts.err == ['A file action is running.', 'This file has no changed contents to accept.']
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_the_detail_panel_says_when_a_file_was_last_rechecked() -> None:
    async def _run() -> None:
        lib = Lib60()
        rec = lib.file(WIN_KEY)
        rec['hash_state'], rec['sha256'] = 'done', 'a' * 64
        async with user_simulation() as user:
            h = await _page(user, lib)
            page = h['page']
            page.library_tab.select_file(WIN_KEY)
            assert 'Never re-checked' in labels(page.library_tab._detail_box)
            rec['verify'] = {'state': 'ok', 'checked_at': 1733100000.0, 'expected': 'a' * 64, 'found': 'a' * 64, 'error': None}
            page.library_tab.refresh_detail()
            assert 'Last re-checked: 2024-12' in labels(page.library_tab._detail_box) or \
                'Last re-checked:' in labels(page.library_tab._detail_box)
            rec['verify'] = dict(CHANGED)
            page.library_tab.refresh_detail()
            text = labels(page.library_tab._detail_box)
            assert 'Stored hash: ' + 'a' * 64 in text and 'Hash found now: ' + 'b' * 64 in text and 'Changed on disk' in text
            rec['hash_state'], rec['sha256'] = 'none', None
            page.library_tab.refresh_detail()
            assert 're-checked' not in labels(page.library_tab._detail_box).lower()  # nothing for a file with no hash
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


# ---------------------------------------------------------------- Settings and the progress strip

def test_the_settings_section_saves_the_two_numbers_and_refuses_bad_ones(monkeypatch) -> None:
    async def _run() -> None:
        lib = Lib60()
        toasts = Toasts(monkeypatch, settings_tab)
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].settings_tab
            assert 'Disk health re-check' in labels(h['page'].tabs.parent_slot.parent)
            assert tab._verify_days_input.value == 0 and tab._verify_budget_input.value == 200
            tab._verify_days_input.value, tab._verify_budget_input.value = 14, 500
            assert tab._verify_state_row.visible  # "Not saved"
            await tab._save_verify()
            assert lib.settings().verify_days == 14 and lib.settings().verify_budget_gb == 500
            assert not tab._verify_state_row.visible
            for days, gb in ((400, 500), (-1, 500), (1.5, 500), (7, 5), (7, 100001), (None, 50)):
                tab._verify_days_input.value, tab._verify_budget_input.value = days, gb
                await tab._save_verify()
                assert (lib.settings().verify_days, lib.settings().verify_budget_gb) == (14, 500), (days, gb)
                assert (tab._verify_days_input.value, tab._verify_budget_input.value) == (14, 500)
            assert len(toasts.err) == 6
            tab._verify_days_input.value = 30
            tab._undo_verify()
            assert tab._verify_days_input.value == 14
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_recheck_now_starts_a_run_and_says_why_it_cannot(monkeypatch) -> None:
    async def _run() -> None:
        lib = Lib60()
        toasts = Toasts(monkeypatch, settings_tab)
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].settings_tab
            assert tab._verify_now_button.text == 'Re-check now'
            await tab._verify_now()
            assert lib.verify_calls == ['start'] and toasts.ok == ['Re-check started: 2 files.']
            lib.start_result = 0
            await tab._verify_now()
            assert 'No file is due' in toasts.ok[-1]
            lib.start_error = 'Hashing is running: re-check when it has finished.'
            await tab._verify_now()
            assert toasts.err == ['Hashing is running: re-check when it has finished.']
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_the_status_line_says_never_run_the_last_run_and_the_next_date() -> None:
    async def _run() -> None:
        lib = Lib60()
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].settings_tab
            tab._poll_verify()
            assert tab._verify_status_label.text == 'Never run. Scheduled re-checks are off.'
            lib.vstatus.update(last={'started': 1733100000.0, 'files': 340, 'bytes': 198 * 1024 ** 3, 'changed': 0,
                                     'errors': 2}, next_due=1733700000.0)
            tab._poll_verify()
            t = tab._verify_status_label.text
            assert 'Last run: ' in t and '340 files checked' in t and '198.0 GB read' in t and '0 changed' in t
            assert '2 could not be read' in t and 'Next due: ' in t
            lib.vstatus['last']['changed'] = 3
            tab._poll_verify()
            assert '3 changed. ' in tab._verify_status_label.text and 'Problems tab' in tab._verify_status_label.text
            lib.vstatus.update(running=True, done=4, total=10, bytes_done=2 * 1024 ** 3, bytes_total=9 * 1024 ** 3)
            tab._poll_verify()
            assert tab._verify_status_label.text == 'Re-checking: 4 of 10 files, 2.0 GB of 9.0 GB read.'
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_the_progress_strip_says_re_checking_not_hashing() -> None:
    async def _run() -> None:
        lib = Lib60()
        async with user_simulation() as user:
            h = await _page(user, lib)
            page = h['page']
            lib._hash.update(running=True, paused=False, current='x', done_bytes=1, total_bytes=10, queue=2,
                             mode='verify')
            page.poll_status()
            assert page._progress_label.text.startswith('Re-checking')
            lib._hash.update(paused=True)
            page.poll_status()
            assert page._progress_label.text.startswith('Re-checking paused')
            lib._hash.update(mode='hash', paused=False)
            page.poll_status()
            assert page._progress_label.text.startswith('Hashing')
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())
