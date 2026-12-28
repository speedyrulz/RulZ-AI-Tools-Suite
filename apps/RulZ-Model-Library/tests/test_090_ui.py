"""0.9.0 in the page: Keep one copy of each, the shared batch dialog, the Runs tab and the picture route. NiceGUI user
simulation with a fake Library."""
from __future__ import annotations

import asyncio
import os
import threading
import time
import types
from pathlib import Path
from typing import Any

from nicegui import ui
from nicegui.testing import user_simulation

from rulz_model_library.ui import app_page, batch_dialog, holding_tab, runs_tab
from test_060_ui import all_buttons, find_button
from test_ui_actions import _page, texts
from test_ui_pages import FakeLibrary

KEEPER = 'wsl:/home/user/ComfyUI/models/loras/style_v1.safetensors'
COPY = r'win:C:\LLM\style_v1_copy.safetensors'
LINK = r'win:C:\LLM\style_v1_link.safetensors'
LINK2 = r'win:C:\LLM\style_v1_link2.safetensors'
NOPE = r'win:C:\LLM\broken.gguf'

PNG = b'\x89PNG\r\n\x1a\n' + b'\x00' * 64


class Changed(ValueError):
    code = 'changed'


class Lib90(FakeLibrary):
    def __init__(self) -> None:
        super().__init__()
        self.plan_calls: list[tuple[list, Any, list]] = []
        self.run_calls: list[tuple[list, Any, list, Any]] = []
        self.changed = 0  # this many delete_many calls answer "the files changed"
        self.fp = 'fp-1'
        self.keep_calls: list[tuple[str, str]] = []
        self.runs: list[dict[str, Any]] = []
        self.skip_group = False
        self.gate: threading.Event | None = None  # when set, plan_batch waits for it
        self.file_threads: list[int] = []

    def file(self, key):
        self.file_threads.append(threading.get_ident())
        return super().file(key)

    # -- planning
    def plan_batch(self, keys, keep=None, include_no_space=()):
        self.plan_calls.append((list(keys), keep, list(include_no_space)))
        if self.gate is not None and len(self.plan_calls) > 1:
            self.gate.wait(5)
        items = []
        for k in keys:
            rec = self.file(k) or {'name': k, 'path': k, 'size': 100}
            item = {'key': k, 'name': rec['name'], 'path': rec['path'], 'side': 'win', 'size': 100,
                    'keeper_key': (keep or {}).get(k, ''), 'frees_no_space': False, 'refusal': '',
                    'warnings': [], 'model_ident': None}
            if k in (LINK, LINK2):
                item.update(name=k.split('\\')[-1], path=k[4:], frees_no_space=True)
            if k == NOPE:
                item['refusal'] = 'That source is turned off.'
            if k == COPY:
                item['warnings'] = ['A workflow uses this file.']
            items.append(item)
        inc = [i for i in items if not i['refusal'] and (not i['frees_no_space'] or i['key'] in include_no_space)]
        return {'items': items, 'total_bytes': 100 * len(inc), 'fingerprint': self.fp}

    def delete_many(self, keys, keep=None, include_no_space=(), fingerprint=None):
        self.run_calls.append((list(keys), keep, list(include_no_space), fingerprint))
        if self.changed:
            self.changed -= 1
            self.fp = 'fp-2'
            raise Changed('The files changed since you looked.')
        self._act.update(running=True, op='batch', name='a.safetensors', done=1, total=len(keys))

    def finish_batch(self, ok: bool, done: list, not_done: list, message: str) -> None:
        self._act.update(running=False, op='batch', name='', done=0, total=0)
        self._act['last'] = {'op': 'batch', 'ok': ok, 'message': message, 'time': time.time(), 'done': done,
                             'not_done': not_done, 'done_names': [d['name'] for d in done],
                             'not_done_names': [d['name'] for d in not_done], 'key': None, 'from_key': None}

    def keep_one_plan(self, rule, root_id=''):
        self.keep_calls.append((rule, root_id))
        groups = [{'sha256': 'a' * 64, 'size': 157_286_400, 'keeper_key': KEEPER, 'delete_keys': [COPY],
                   'left_alone': [{'key': NOPE, 'name': 'broken.gguf', 'path': r'C:\LLM\broken.gguf',
                                   'reason': 'That source is turned off.'}], 'skipped': ''},
                  {'sha256': 'b' * 64, 'size': 10, 'keeper_key': '', 'delete_keys': [], 'left_alone': [],
                   'skipped': 'No copy here can be kept.'}]
        return groups

    def runs_view(self):
        return [dict(r) for r in self.runs]


def run_with(files: int = 3) -> dict[str, Any]:
    fl = []
    for n in range(files):
        fl.append({'key': f'win:C:\\out\\job_{(n + 1) * 100:06d}.safetensors', 'name': f'job_{(n + 1) * 100:06d}.safetensors',
                   'path': f'C:\\out\\job_{(n + 1) * 100:06d}.safetensors', 'side': 'win', 'size': 1000 * (n + 1),
                   'mtime': 1733000000.0 + n, 'epoch': None, 'step': (n + 1) * 100, 'how': 'folder',
                   'preview': '', 'samples': []})
    return {'run_id': 'r1', 'job': 'job', 'started': 1733000000.0, 'trigger_word': 'trg', 'arch': 'flux', 'files': fl}


async def until(pred: Any, timeout: float = 5.0) -> None:
    end = time.monotonic() + timeout
    while not pred() and time.monotonic() < end:
        await asyncio.sleep(0.05)
    assert pred()


def dialog_text(bd: Any) -> str:
    return '\n'.join(texts(bd.dialog))


def btn(bd: Any, text: str) -> Any:
    return find_button(bd.dialog, text)


# ---------------------------------------------------------------- Keep one copy of each

def test_keep_one_dialog_lists_the_groups_and_continue_opens_the_batch_dialog() -> None:
    async def _run() -> None:
        lib = Lib90()
        async with user_simulation() as user:
            h = await _page(user, lib)
            page = h['page']
            keep_btn = find_button(page.duplicates_tab._list_box.parent_slot.parent, 'Keep one copy of each')
            assert keep_btn.enabled
            kd = page.actions.open_keep_one()
            await until(lambda: not kd.pending)
            text = dialog_text(kd)
            assert kd.rule == 'oldest'
            assert 'Kept: style_v1.safetensors' in text
            assert 'To Holding: style_v1_copy.safetensors' in text
            assert 'Left alone: broken.gguf' in text and 'That source is turned off.' in text
            assert 'No copy here can be kept.' in text  # the skipped group has its reason and no tick
            assert len([e for e in kd.dialog.descendants() if isinstance(e, ui.checkbox)]) == 1
            assert lib.keep_calls[-1] == ('oldest', '')
            assert kd.continue_btn.enabled
            # the folder select shows for the folder rule and the plan is made again with that folder
            kd._on_rule('folder')
            await until(lambda: lib.keep_calls[-1][0] == 'folder' and not kd.pending)
            assert lib.keep_calls[-1][1] == 'win-llm' or lib.keep_calls[-1][1] == 'wsl-comfyui'
            kd._continue()
            assert kd.closed
            await until(lambda: lib.plan_calls)
            assert lib.plan_calls[-1][0] == [COPY] and lib.plan_calls[-1][1] == {COPY: KEEPER}
            bd = page.actions.dialogs[-1]
            assert isinstance(bd, batch_dialog.BatchDialog)
            await until(lambda: not bd.pending)
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_unticking_every_group_turns_continue_off() -> None:
    async def _run() -> None:
        lib = Lib90()
        async with user_simulation() as user:
            h = await _page(user, lib)
            kd = h['page'].actions.open_keep_one()
            await until(lambda: not kd.pending)
            (box,) = [e for e in kd.dialog.descendants() if isinstance(e, ui.checkbox)]
            box.set_value(False)
            assert not kd.continue_btn.enabled
            box.set_value(True)
            assert kd.continue_btn.enabled
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


# ---------------------------------------------------------------- the batch dialog

def test_batch_dialog_shows_items_warnings_refusals_and_the_hard_link_tick_replans() -> None:
    async def _run() -> None:
        lib = Lib90()
        async with user_simulation() as user:
            h = await _page(user, lib)
            bd = h['page'].actions.open_batch([COPY, LINK, NOPE], {COPY: KEEPER, LINK: KEEPER, NOPE: KEEPER},
                                              title='Keep one copy of each')
            await until(lambda: not bd.pending)
            text = dialog_text(bd)
            assert '1 file to move to Holding' in text
            assert 'style_v1_copy.safetensors' in text and 'A workflow uses this file.' in text
            assert 'Kept: /home/user/ComfyUI/models/loras/style_v1.safetensors' in text
            assert 'Frees no space' in text
            assert 'Left as they are (1)' in text and 'That source is turned off.' in text
            assert 'restored one at a time' in text
            assert btn(bd, 'Move to Holding').enabled
            (tick,) = [e for e in bd.dialog.descendants() if isinstance(e, ui.checkbox)]
            assert tick.value is False
            tick.set_value(True)  # moving the link anyway: planned again with include_no_space
            await until(lambda: lib.plan_calls[-1][2] == [LINK] and not bd.pending)
            assert '2 files to move to Holding' in dialog_text(bd)
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_move_to_holding_is_off_when_nothing_is_included() -> None:
    async def _run() -> None:
        lib = Lib90()
        async with user_simulation() as user:
            h = await _page(user, lib)
            bd = h['page'].actions.open_batch([LINK, NOPE], {LINK: KEEPER, NOPE: KEEPER})
            await until(lambda: not bd.pending)
            assert not btn(bd, 'Move to Holding').enabled
            assert 'Nothing is left to move.' in dialog_text(bd)
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_a_changed_plan_says_so_and_plans_again_with_the_new_fingerprint() -> None:
    async def _run() -> None:
        lib = Lib90()
        lib.changed = 1
        async with user_simulation() as user:
            h = await _page(user, lib)
            bd = h['page'].actions.open_batch([COPY], {COPY: KEEPER})
            await until(lambda: not bd.pending)
            await bd._start()
            assert lib.run_calls[-1][3] == 'fp-1'
            assert bd.stage == 'plan'  # still the plan: nothing ran
            assert batch_dialog.CHANGED_TEXT in dialog_text(bd)
            assert len(lib.plan_calls) == 2  # planned again
            assert bd.plan['fingerprint'] == 'fp-2'
            assert btn(bd, 'Move to Holding').enabled  # the user confirms the new list
            await bd._start()
            assert lib.run_calls[-1][3] == 'fp-2' and bd.stage == 'running'
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_progress_cancel_and_the_result_lists_done_and_not_done() -> None:
    async def _run() -> None:
        lib = Lib90()
        async with user_simulation() as user:
            h = await _page(user, lib)
            bd = h['page'].actions.open_batch([COPY, KEEPER])
            await until(lambda: not bd.pending)
            await bd._start()
            assert bd.stage == 'running' and lib.run_calls[-1][0] == [COPY, KEEPER]
            bd._poll()
            assert '1 of 2 files' in dialog_text(bd) and 'Moving a.safetensors' in dialog_text(bd)
            assert btn(bd, 'Cancel').enabled
            bd._cancel_batch()
            assert ('cancel_action', None) in lib.calls
            lib.finish_batch(False, [{'name': 'style_v1_copy.safetensors', 'path': r'C:\LLM\style_v1_copy.safetensors',
                                      'key': COPY}],
                             [{'name': 'style_v1.safetensors', 'path': '/home/user/x.safetensors', 'key': KEEPER}],
                             'Stopped: Cancelled.')
            bd._poll()
            assert bd.stage == 'result'
            text = dialog_text(bd)
            assert 'Moved to Holding (1)' in text and 'style_v1_copy.safetensors' in text
            assert 'Not moved (1)' in text and 'style_v1.safetensors' in text and 'Stopped: Cancelled.' in text
            assert btn(bd, 'Close').enabled
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_the_page_strip_counts_files_for_a_batch_and_the_history_marks_batch_rows() -> None:
    assert app_page.OP_LABELS['batch'] == 'Moving to Holding'
    rows = holding_tab.history_rows([{'time': 1.0, 'op': 'delete', 'label': 'Delete', 'name': 'a', 'batch': 'b1',
                                      'result': 'done'},
                                     {'time': 2.0, 'op': 'delete', 'label': 'Delete', 'name': 'b', 'batch': '',
                                      'result': 'done'}])
    assert rows[0]['what'] == 'Delete (in a batch)' and rows[1]['what'] == 'Delete'


# ---------------------------------------------------------------- the Runs tab

def test_runs_tab_lists_files_in_step_order_and_keeps_at_least_one_ticked() -> None:
    async def _run() -> None:
        lib = Lib90()
        lib.runs = [run_with(3)]
        async with user_simulation() as user:
            h = await _page(user, lib)
            page = h['page']
            assert page.runs_tab is not None
            await page.runs_tab.refresh_async(True)
            tab = page.runs_tab
            text = '\n'.join(texts(tab._box))
            assert text.index('Step 100') < text.index('Step 200') < text.index('Step 300')
            assert 'trg' in text and 'job' in text
            boxes = [e for e in tab._box.descendants() if isinstance(e, ui.checkbox)]
            assert [b.value for b in boxes] == [True, True, True]  # all ticked by default
            boxes[0].set_value(False)
            boxes[1].set_value(False)
            assert boxes[2].value is True
            boxes[2].set_value(False)  # the last one cannot be unticked
            assert boxes[2].value is True
            assert tab.kept['r1'] == {run_with(3)['files'][2]['key']}
            assert 'to Holding' in '\n'.join(texts(tab._box))
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_move_the_others_plans_the_unticked_files() -> None:
    async def _run() -> None:
        lib = Lib90()
        r = run_with(3)
        lib.runs = [r]
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].runs_tab
            await tab.refresh_async(True)
            boxes = [e for e in tab._box.descendants() if isinstance(e, ui.checkbox)]
            boxes[0].set_value(False)
            move = find_button(tab._box, 'Move the others to Holding')
            assert move.enabled
            tab._move_others('r1')
            await until(lambda: lib.plan_calls)
            assert lib.plan_calls[-1] == ([r['files'][0]['key']], None, [])
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_move_the_others_is_off_when_everything_is_ticked_and_the_tab_is_after_space() -> None:
    async def _run() -> None:
        lib = Lib90()
        lib.runs = [run_with(2)]
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].runs_tab
            await tab.refresh_async(True)
            assert not find_button(tab._box, 'Move the others to Holding').enabled
            names = [t.props.get('name') for t in h['page'].tabs.default_slot.children]
            assert names.index('runs') == names.index('space') + 1
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_a_library_without_runs_has_no_runs_tab() -> None:
    async def _run() -> None:
        async with user_simulation() as user:
            h = await _page(user, FakeLibrary())
            assert h['page'].runs_tab is None
            assert 'runs' not in [t.props.get('name') for t in h['page'].tabs.default_slot.children]
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


# ---------------------------------------------------------------- the picture route

def test_the_picture_route_serves_only_listed_pictures(tmp_path) -> None:
    good = tmp_path / 'step000100_0.png'
    good.write_bytes(PNG)
    other = tmp_path / 'other.png'
    other.write_bytes(PNG)
    note = tmp_path / 'secret.txt'
    note.write_bytes(PNG)  # a picture's bytes, but not a picture's name
    fake = tmp_path / 'fake.png'
    fake.write_bytes(b'not a picture at all')
    big = tmp_path / 'big.png'
    big.write_bytes(PNG + b'\x00' * (runs_tab.MAX_PICTURE + 1))
    pics = runs_tab.RunPictures()
    run = run_with(2)
    run['files'][0]['preview'] = str(good)
    run['files'][0]['samples'] = [str(note), str(fake), str(big)]
    pics.set_from_runs([run])
    ok = runs_tab.picture_response(pics, str(good))
    assert ok.status_code == 200 and ok.media_type == 'image/png' and ok.body == PNG
    assert runs_tab.picture_response(pics, str(other)).status_code == 404  # a picture, but not in the answer
    assert runs_tab.picture_response(pics, str(tmp_path / 'sub' / '..' / 'other.png')).status_code == 404
    assert runs_tab.picture_response(pics, str(note)).status_code == 404  # not a picture extension
    assert runs_tab.picture_response(pics, str(fake)).status_code == 404  # not picture bytes
    assert runs_tab.picture_response(pics, str(big)).status_code == 404  # over 32 MB
    assert runs_tab.picture_response(pics, '').status_code == 404
    assert runs_tab.picture_response(pics, str(tmp_path / 'gone.png')).status_code == 404
    # a newer answer replaces the list: the old picture is no longer served
    pics.set_from_runs([])
    assert runs_tab.picture_response(pics, str(good)).status_code == 404
    assert runs_tab.picture_url(r'C:\a b\x.png') == '/run-picture?path=C%3A%5Ca%20b%5Cx.png'


def test_the_route_is_registered_and_refuses_an_unlisted_path(tmp_path) -> None:
    async def _run() -> None:
        from nicegui import app
        lib = Lib90()
        async with user_simulation() as user:
            app_page.register_pages(lib)
            paths = {getattr(r, 'path', '') for r in app.routes}
            assert '/run-picture' in paths
            await user.open('/')
            outside = tmp_path / 'outside.png'
            outside.write_bytes(PNG)
            runs_tab.RUN_PICTURES.set_from_runs([])
            resp = runs_tab.picture_response(runs_tab.RUN_PICTURES, str(outside))
            assert resp.status_code == 404
            runs_tab.RUN_PICTURES.set_from_runs([{'files': [{'preview': str(outside), 'samples': []}]}])
            assert runs_tab.picture_response(runs_tab.RUN_PICTURES, str(outside)).status_code == 200
            runs_tab.RUN_PICTURES.set_from_runs([])

    asyncio.run(_run())


def test_the_runs_tab_lists_its_pictures_for_the_route(tmp_path) -> None:
    async def _run() -> None:
        lib = Lib90()
        pic = tmp_path / 'p.png'
        pic.write_bytes(PNG)
        r = run_with(2)
        r['files'][0]['preview'] = str(pic)
        lib.runs = [r]
        async with user_simulation() as user:
            h = await _page(user, lib)
            await h['page'].runs_tab.refresh_async(True)
            assert runs_tab.RUN_PICTURES.lookup(str(pic)) == str(pic)
            assert runs_tab.RUN_PICTURES.lookup(str(tmp_path / 'q.png')) is None
            runs_tab.RUN_PICTURES.set_from_runs([])
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_the_version_is_the_same_in_both_places() -> None:
    import tomllib
    import rulz_model_library
    project = tomllib.loads((Path(__file__).parents[1] / 'pyproject.toml').read_text(encoding='utf-8'))
    assert rulz_model_library.__version__ == project['project']['version']


# ---------------------------------------------------------------- review fixes

def test_the_picture_route_refuses_a_path_that_is_or_goes_through_a_link(tmp_path, monkeypatch) -> None:
    pic = tmp_path / 'p.png'
    pic.write_bytes(PNG)
    pics = runs_tab.RunPictures()
    pics.set_from_runs([{'files': [{'preview': str(pic), 'samples': []}]}])
    assert runs_tab.picture_response(pics, str(pic)).status_code == 200
    # a link or junction somewhere in the chain: the real path is not the listed one
    other = tmp_path / 'other.png'
    other.write_bytes(PNG)
    with monkeypatch.context() as m:
        m.setattr(os.path, 'realpath', lambda p, **k: str(other))
        assert runs_tab.picture_response(pics, str(pic)).status_code == 404
    # the file was swapped between the check and the open: the open handle is not the file that was looked at
    real_lstat = os.lstat

    def other_file(p, **k):
        st = real_lstat(p, **k)
        return types.SimpleNamespace(st_mode=st.st_mode, st_dev=st.st_dev, st_ino=st.st_ino + 1, st_size=st.st_size)

    with monkeypatch.context() as m:
        m.setattr(os, 'lstat', other_file)
        assert runs_tab.picture_response(pics, str(pic)).status_code == 404
    assert runs_tab.picture_response(pics, str(pic)).status_code == 200


def test_the_picture_route_refuses_a_linked_parent_folder(tmp_path) -> None:
    real = tmp_path / 'real'
    real.mkdir()
    (real / 'p.png').write_bytes(PNG)
    link = tmp_path / 'link'
    try:
        os.symlink(real, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        import pytest
        pytest.skip('no permission to make a link here')
    pics = runs_tab.RunPictures()
    pics.set_from_runs([{'files': [{'preview': str(link / 'p.png'), 'samples': []}]}])
    assert runs_tab.picture_response(pics, str(link / 'p.png')).status_code == 404


def test_the_keepers_are_looked_up_off_the_ui_loop() -> None:
    async def _run() -> None:
        lib = Lib90()
        async with user_simulation() as user:
            h = await _page(user, lib)
            lib.file_threads.clear()
            bd = h['page'].actions.open_batch([COPY], {COPY: KEEPER})
            await until(lambda: not bd.pending)
            assert 'Kept: /home/user/ComfyUI/models/loras/style_v1.safetensors' in dialog_text(bd)
            assert lib.file_threads and threading.get_ident() not in lib.file_threads
            lib.file_threads.clear()
            bd._render()  # drawing again asks the Library nothing
            assert lib.file_threads == []
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_ticks_made_while_a_plan_is_pending_are_kept_and_sent() -> None:
    async def _run() -> None:
        lib = Lib90()
        async with user_simulation() as user:
            h = await _page(user, lib)
            bd = h['page'].actions.open_batch([COPY, LINK, LINK2], {COPY: KEEPER, LINK: KEEPER, LINK2: KEEPER})
            await until(lambda: not bd.pending)
            lib.gate = threading.Event()
            boxes = [e for e in bd.dialog.descendants() if isinstance(e, ui.checkbox)]
            assert len(boxes) == 2
            boxes[0].set_value(True)
            await until(lambda: bd.pending and len(lib.plan_calls) == 2)
            boxes[1].set_value(True)  # the first re-plan has not come back yet
            lib.gate.set()
            await until(lambda: not bd.pending and len(lib.plan_calls) == 3)
            assert sorted(lib.plan_calls[-1][2]) == sorted([LINK, LINK2])
            assert bd.include_no_space == {LINK, LINK2}
            assert [e.value for e in bd.dialog.descendants() if isinstance(e, ui.checkbox)] == [True, True]
            assert '3 files to move to Holding' in dialog_text(bd)
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())
