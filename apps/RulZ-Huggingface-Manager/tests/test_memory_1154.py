"""HF Manager 1.15.4: less memory for big listings, downloads of small files and long transfers, with the same results."""

from __future__ import annotations

import hashlib
import json
import threading
import weakref
from pathlib import Path

import pytest
from fake_hub import FakeHub, blob_id
from huggingface_hub import HfApi
from huggingface_hub.hf_api import RepoFile, RepoFolder

from rulz_hf_manager import hub, remote_agent

SHA = 'c' * 40


def test_a_listing_does_not_keep_the_hub_objects(monkeypatch):
    seen = []

    class Api:
        def list_repo_tree(self, *a, **k):
            for i in range(3):
                item = RepoFile(path=f'd/f{i}', size=i, oid=f'{i:040x}', lfs={'oid': f'{i:064x}', 'size': i, 'pointerSize': 1},
                                xetHash=f'x{i}')
                seen.append(weakref.ref(item))
                yield item
            yield RepoFolder(path='d/sub', oid='1')
    monkeypatch.setattr(hub, 'api', lambda: Api())
    fs = hub.RepoFS('model', 'u/m')
    for listing in (fs.list_files, lambda: fs._files_at(SHA, [hub.Entry('d', True)])):
        files = listing()
        assert [(f.path, f.size, f.sha256, f.xet_hash, f.lfs) for f in files] == \
            [(f'd/f{i}', i, f'{i:064x}', f'x{i}', True) for i in range(3)]
        assert all(f.raw is not None for f in files)  # None means "new folder, not on the Hub yet"
        assert [r() for r in seen] == [None] * 3
        seen.clear()


def test_a_mirror_upload_does_not_hold_the_listing(monkeypatch, tmp_path):
    (tmp_path / 'keep.txt').write_text('x')

    class E(hub.Entry):  # hub.Entry has no weak references
        pass
    held = []

    def list_files(self, folder=''):
        files = [E(p, False, size=1, blob_id='b') for p in ('keep.txt', 'old1', 'old2')]
        held.extend(weakref.ref(f) for f in files)
        return files
    alive = []

    class Api:
        def upload_folder(self, **k):
            alive.append([r() for r in held])
    monkeypatch.setattr(hub, 'api', lambda: Api())
    monkeypatch.setattr(hub.RepoFS, 'list_files', list_files)
    looked = []
    monkeypatch.setattr(hub.RepoFS, '_look_at_head', lambda self, paths: (looked.append(paths), (SHA, {}))[1])
    hub.RepoFS('model', 'u/m').upload_folder(tmp_path, '', 'msg', mirror=True)
    assert alive == [[None] * 3] and looked == [['old1', 'old2']]


@pytest.mark.parametrize('case', ['good', 'wrong', 'longer', 'shorter', 'cut'])
def test_a_small_file_goes_to_disk_whole_or_not_at_all(monkeypatch, tmp_path, case):
    data = b'0123456789' * 30_000
    fake = FakeHub({'u/m': {'a/x.json': data}})
    try:
        listed = {'longer': data[:-1], 'shorter': data + b'1'}.get(case, data)
        if case == 'wrong':
            fake.files['u/m']['a/x.json'] = b'X' + data[1:]
        if case == 'cut':
            fake.cut.add('a/x.json')
        monkeypatch.setattr(hub, 'api', lambda a=HfApi(endpoint=fake.url, token='t'): a)
        entry = hub.Entry('a/x.json', False, size=len(listed), blob_id=blob_id(listed))
        assert hub.RepoFS('model', 'u/m')._download_small(entry, SHA, tmp_path) is (case == 'good')
        files = [p for p in tmp_path.rglob('*') if p.is_file()]
        if case == 'good':
            assert (tmp_path / 'a/x.json').read_bytes() == data
            assert not [p for p in files if p.name.endswith('.incomplete')]
        else:
            assert files == []  # no half file, and no temporary one left behind
    finally:
        fake.close()


def test_a_retry_after_a_cut_answer_starts_over(monkeypatch):
    data = b'0123456789' * 30_000
    fake = FakeHub({'u/m': {'x.json': data}})
    monkeypatch.setattr(hub.time, 'sleep', lambda s: None)
    try:
        fake.cut.add('x.json')
        entry = hub.Entry('x.json', False, size=len(data), blob_id=blob_id(data))
        got = hub._git_file_content(HfApi(endpoint=fake.url, token='t'), 'model', 'u/m', entry, SHA, retries=2)
        assert type(got) is bytes and hashlib.sha1(got).digest() == hashlib.sha1(data).digest()
    finally:
        fake.close()


def _job(monkeypatch, tmp_path, job: dict, status: dict) -> list[str]:
    monkeypatch.setattr(remote_agent, 'JOBS', str(tmp_path))
    folder = tmp_path / 'j1'
    folder.mkdir()
    (folder / 'job.json').write_text(json.dumps(job))
    (folder / 'status.json').write_text(json.dumps(status))
    read, real = [], remote_agent.read_json
    monkeypatch.setattr(remote_agent, 'read_json', lambda p, d=None: (read.append(Path(p).name), real(p, d))[1])
    return read


JOB = {'id': 'j1', 'title': 'T', 'dest': '/w', 'mode': 'keep', 'created': 5.0, 'items': []}


def test_a_poll_does_not_read_the_file_list(monkeypatch, tmp_path):
    full = {'id': 'j1', 'state': 'done', **{k: JOB[k] for k in ('title', 'dest', 'mode', 'created')}, 'token_sent': True}
    read = _job(monkeypatch, tmp_path, {**JOB, 'token_sent': True}, full)
    assert remote_agent.job_status('j1') == full and read == ['status.json']


@pytest.mark.parametrize('job', [JOB, {**JOB, 'token_sent': False}], ids=['before 1.8.3', 'before 1.15.4'])
def test_a_job_of_an_older_helper_reads_as_before(monkeypatch, tmp_path, job):
    read = _job(monkeypatch, tmp_path, job, {'state': 'done'})
    st = remote_agent.job_status('j1')
    assert (st['title'], st['dest'], st['mode'], st['created']) == ('T', '/w', 'keep', 5.0)
    assert st.get('token_sent', 'absent') == job.get('token_sent', 'absent') and 'job.json' in read


@pytest.mark.parametrize('sent', [True, False, None])
def test_the_runner_writes_whether_the_token_went(monkeypatch, tmp_path, sent):
    folder = tmp_path / 'job'
    folder.mkdir()
    (folder / 'job.json').write_text(json.dumps({**JOB, **({} if sent is None else {'token_sent': sent})}))
    remote_agent.Runner(str(folder)).write(state='running')
    assert json.loads((folder / 'status.json').read_text()).get('token_sent') is sent


def test_shell_output_loses_no_line_between_two_threads():
    from rulz_hf_manager.ui.vast_page import ShellOutput
    out, got = ShellOutput(100_000), []

    def put() -> None:
        for i in range(20_000):
            out.put('line', str(i))
        out.put('done', '')
    threading.Thread(target=put).start()
    finished = False
    while not finished:
        lines, _, finished = out.take()
        got += lines
    assert got == [str(i) for i in range(20_000)]


# ---------------------------------------------------------------- previews

@pytest.mark.parametrize('name', ['notes.txt', 'data.json', 'pic.png'])
@pytest.mark.parametrize('edit', [False, True])
def test_a_closed_preview_lets_go_of_the_file(monkeypatch, name, edit):
    """Without waiting for Python's garbage collection: the elements of a deleted dialog and their handlers refer to
    each other, and kept the text of every closed preview (two copies after Edit)."""
    import asyncio

    from nicegui import ui
    from test_audit_1213_ui import Browse, callback_of, event, own_slot
    image = name.endswith('.png')
    if image and edit:
        pytest.skip('a picture has no Edit')
    data = {'pic.png': b'\x89PNG' + b'q' * 3000, 'data.json': b'{"a": "' + b'q' * 3000 + b'"}'}.get(name, b'q' * 3000)
    page = Browse(monkeypatch, [hub.Entry(name, False, size=len(data), raw=True)], files={name: data})

    def held(elements) -> int:
        return sum(len(v) for e in elements for v in e.props.values() if isinstance(v, str) and len(v) > 1000)

    async def main():
        await page.open_browser()
        with own_slot(page.table):
            await page.handler(page.table, 'row_action')(event(page.table, {'action': 'preview', 'row': {'path': name}}))
        shown = page.find(ui.image if image else ui.codemirror)
        dialog = next(d for d in page.dialogs() if any(e is shown[0] for e in d.descendants()))
        assert held(shown) >= 3000
        if edit:
            await page.press(page.button('Edit'))
            assert held(shown) == 0, 'the viewer kept its copy next to the editor'
            shown += page.find(ui.codemirror)
            assert shown[-1].value == data.decode()
        save = None if image else callback_of(page.button('Save'))
        with page.client:
            dialog.close()
        await page.send(dialog, 'hide')  # the browser says the closing animation is over
        await page.settle()
        assert dialog.is_deleted and held(shown) == 0
        if save:  # a late click on Save must never write the emptied text over the file
            with page.client:
                await save()
            assert page.fs.writes == [] and not page.dialogs()
    asyncio.run(main())


# ---------------------------------------------------------------- 1.15.5: closed tabs

def _browse(monkeypatch, files=None):
    from test_audit_1213_ui import Browse
    return Browse(monkeypatch, [hub.Entry(f'f{i}.txt', False, size=3000, raw=True) for i in range(3)], files=files)


def _state(page) -> dict:
    """The page's own ``state``, from the function that runs when the tab is closed."""
    fn = next(h for h in page.client.delete_handlers if h.__name__ == 'tab_closed')
    return fn.__closure__[fn.__code__.co_freevars.index('state')].cell_contents


def test_a_closed_tab_lets_go_of_its_listing_but_a_started_job_keeps_its_files(monkeypatch):
    import asyncio

    from nicegui import ui
    from test_audit_1213_ui import callback_of, own_slot

    from rulz_hf_manager.ui import browser
    page, jobs, got = _browse(monkeypatch), [], []
    monkeypatch.setattr(browser, 'run_job', lambda title, work, **kw: jobs.append(work))
    page.fs.download = lambda entries, target, job: got.extend(e.path for e in entries)

    async def main():
        await page.open_browser()
        state = _state(page)
        assert len(page.table.rows) == len(state['entries']) == 3 and state['dates']
        page.table.selected[:] = page.table.rows[:2]
        item = next(m for m in page.find(ui.menu_item)
                    if any(getattr(d, 'text', '') == 'To my download folder' for d in (m, *m.descendants())))
        with own_slot(item):
            await callback_of(item)()
        page.client.delete()
        assert not (page.table.rows or page.table.selected or state['entries'] or state['dates'])
    asyncio.run(main())
    jobs[0](None)  # it was started before the tab was closed
    assert got == ['f0.txt', 'f1.txt']


def test_a_listing_that_arrives_after_the_tab_closed_is_dropped(monkeypatch):
    import asyncio

    from nicegui import ui
    from test_audit_1213_ui import callback_of, own_slot
    page, gate, asked = _browse(monkeypatch), threading.Event(), threading.Event()

    async def main():
        await page.open_browser()
        state, entries = _state(page), page.fs.entries

        def slow(folder):
            asked.set()
            gate.wait(5)
            return list(entries)
        page.fs.list_dir = slow
        refresh = page.find(ui.button, lambda b: b.props.get('icon') == 'refresh')[0]
        with own_slot(refresh):
            going = asyncio.ensure_future(callback_of(refresh)())
        assert await asyncio.to_thread(asked.wait, 5)
        page.client.delete()
        gate.set()
        await going
        assert not state['entries'] and not page.table.rows
    asyncio.run(main())


def test_previews_left_open_go_with_their_tab(monkeypatch):
    import asyncio

    from nicegui import ui
    from test_audit_1213_ui import event, own_slot
    page = _browse(monkeypatch, files={'f0.txt': b'q' * 3000, 'f1.txt': b'r' * 3000})

    async def main():
        await page.open_browser()
        for name in ('f0.txt', 'f1.txt'):  # the second one opens on top of the first
            with own_slot(page.table):
                await page.handler(page.table, 'row_action')(event(page.table, {'action': 'preview', 'row': {'path': name}}))
        viewers = page.find(ui.codemirror)
        assert [len(v.value) for v in viewers] == [3000, 3000]
        page.client.delete()
        assert [v.value for v in viewers] == ['', '']
    asyncio.run(main())


def test_a_preview_still_loading_when_the_tab_closes_is_not_made(monkeypatch):
    import asyncio

    from nicegui import ui
    from test_audit_1213_ui import event, own_slot
    page, gate, asked, made = _browse(monkeypatch), threading.Event(), threading.Event(), []

    def slow(path):
        asked.set()
        gate.wait(5)
        return b'q' * 3000
    page.fs.read_bytes = slow

    async def main():
        await page.open_browser()

        async def look() -> None:
            with own_slot(page.table):
                await page.handler(page.table, 'row_action')(event(page.table, {'action': 'preview', 'row': {'path': 'f0.txt'}}))
        going = asyncio.ensure_future(look())
        assert await asyncio.to_thread(asked.wait, 5)
        page.client.delete()
        monkeypatch.setattr(ui, 'codemirror', lambda *a, **k: made.append(a))
        gate.set()
        await going
        assert not made
    asyncio.run(main())
