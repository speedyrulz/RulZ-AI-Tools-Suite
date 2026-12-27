"""Regression tests for the 2026-12-26 audit: a zip for a tab that is gone, the folder of the Send dialog after the
cache layout, long Windows paths, a file that goes to two places on the instance. No network, no instance."""

from __future__ import annotations

import asyncio
import errno
import hashlib
import json
import sys
import threading
import time
import zipfile
from pathlib import Path

import pytest
from nicegui import ui

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mem_hub import MemHub  # noqa: E402
from test_1220_search_ui import run, tab  # noqa: E402,F401
from test_audit_1213_ui import fresh_settings, fresh_warnings, press_in_slot  # noqa: E402,F401
from test_audit_1222_ui import dest_box, open_send, send_page  # noqa: E402
from test_ui_new_look import new_look  # noqa: E402

from rulz_hf_manager import config, hub, remote_agent, vast  # noqa: E402
from rulz_hf_manager.jobs import Job, manager  # noqa: E402
from rulz_hf_manager.ui import browser, common  # noqa: E402

ZIP = 'Through the browser (single file / zip)'


# ---------------------------------------------------------------- a file for the browser, and the tab is not there

@pytest.fixture
def handed(monkeypatch):
    """What the tabs were given to save."""
    names: list[str] = []

    def file(path, name=None):
        if not Path(path).is_file():
            raise FileNotFoundError(path)
        names.append(name)
    monkeypatch.setattr(ui.download, 'file', file)
    return names


@pytest.fixture
def zipping(monkeypatch):
    """The zip is made only once it is let go. ``begun`` waits until its job is at it."""
    gate = threading.Event()
    real = hub.RepoFS.download_to_temp

    def held(fs, *a, **k):
        assert gate.wait(20)
        return real(fs, *a, **k)
    monkeypatch.setattr(hub.RepoFS, 'download_to_temp', held)

    async def begun() -> None:
        for _ in range(1000):
            if manager.jobs and manager.jobs[0].status == 'running':
                return
            await asyncio.sleep(0.01)
        raise AssertionError('no job was started')
    gate.begun = begun
    yield gate
    gate.set()


def saving(client) -> list[ui.button]:
    """The Save buttons of the Activity list, drawn in this tab."""
    with client:
        box = ui.column()
        with box:
            common._job_list({})
    return [e for e in box.descendants() if isinstance(e, ui.button) and e.text == 'Save']


def test_a_zip_waits_for_a_tab_that_is_away_for_a_moment(tab, handed, zipping):  # noqa: F811
    async def main():
        page = tab()
        await page.start()
        page.tick('a', 'README.md')
        await page.menu(ZIP)
        await zipping.begun()
        page.online = False  # the laptop sleeps, or the Wi-Fi is gone
        zipping.set()
        await page.done()
        assert manager.jobs[0].status == 'done' and handed == []
        assert not any('downloading' in text for text in page.said)
        page.online = True
        for handler in list(page.client.connect_handlers):  # as NiceGUI does when the tab is back
            result = handler() if not handler.__code__.co_argcount else handler(page.client)
            if asyncio.iscoroutine(result):
                await result
        assert handed == ['r.zip'] and page.said[-1] == 'r.zip is downloading in your browser'
        assert manager.jobs[0].result is None and not saving(page.client)
    run(main)


@pytest.mark.parametrize('look', ['old', 'new'])
def test_a_zip_for_a_tab_that_is_gone_can_be_saved_from_activity(tab, handed, zipping, look):  # noqa: F811
    if look == 'new':
        new_look()

    async def main():
        page = tab()
        await page.start()
        page.tick('a', 'README.md')
        await page.menu(ZIP)
        await zipping.begun()
        page.client.delete()  # the user went to another page
        zipping.set()
        await page.done()
        job = manager.jobs[0]
        assert job.status == 'done' and handed == [] and job.result[0].is_file()
        await page.start()  # that one
        shape = common._job_shape(job)
        if look == 'new':  # the panel can be opened, although nothing runs and nothing waits for a Retry
            next(t for t in reversed(page.repeating) if getattr(t, '__name__', '') == 'tick')()
            assert '1 job finished' in [e.text for e in page.find(ui.label) if page.seen(e)]
        first, second = saving(page.client)[0], saving(page.client)[0]
        await page.press(first)
        assert handed == ['r.zip'] and 'r.zip is downloading in your browser' in page.said
        await page.press(second)  # the same card in another tab: it is given once
        assert handed == ['r.zip'] and not saving(page.client) and common._job_shape(job) != shape
    run(main)


def test_a_zip_that_is_not_kept_any_more_is_not_offered(tab, monkeypatch, handed, tmp_path):  # noqa: F811
    folder = tmp_path / (hub.DOWNLOAD_PREFIX + 'x')
    folder.mkdir()
    (folder / 'r.zip').write_bytes(b'zip')

    async def main():
        page = tab()
        await page.start()
        jobs = [Job(n, 'Prepare r', status='done', result=(folder / 'r.zip', 'r.zip')) for n in (1, 2)]
        manager.jobs = jobs[:1]
        monkeypatch.setattr(browser, '_temp_downloads', [(folder / 'r.zip', 0.0)])
        assert len(saving(page.client)) == 1
        browser._sweep_downloads(7 * 3600)
        assert not folder.exists() and jobs[0].result is None and not saving(page.client)
        manager.jobs = jobs[1:]  # removed by somebody else
        await page.press(saving(page.client)[0])
        assert page.said[-1] == 'r.zip is not kept any more. Download it again.'
        assert handed == [] and not saving(page.client)
    run(main)


# ---------------------------------------------------------------- the Send dialog: back from the cache layout

LORAS, HOME = '/workspace/ComfyUI/models/loras', '/workspace/.hf_home'


@pytest.fixture
def send(monkeypatch):
    """The page with an instance, what was sent, and what its ``info`` answers (None: it cannot be reached)."""
    page, sent = send_page(monkeypatch), []
    monkeypatch.setattr(vast, 'start_transfer',
                        lambda plan, path, mode, *a: sent.append((mode, path)) or {'id': 'j'})
    page.homes = [HOME]

    def hook(cmd, conn, args):
        if cmd == 'info':
            if page.homes is None:
                raise vast.VastError('no answer')
            return {'gpus': ['RTX'], 'hf_home': list(page.homes), 'workspace': {'free': 10 ** 12, 'total': 10 ** 12}}
        return {'free': 10 ** 12, 'exists': True} if cmd == 'df' else None
    page.hook = hook
    config.get().vast_recent_dests = [LORAS]
    return page, sent


async def pick(page, layout: str) -> str:
    page.find(ui.radio)[0].value = layout
    await page.settle()
    return dest_box(page).value


@pytest.mark.parametrize('typed', ['', '/workspace/ComfyUI/models/vae'])
def test_a_look_at_the_cache_layout_does_not_keep_its_folder(send, typed):
    page, sent = send
    config.get().vast_layout = 'keep'

    async def main():
        task = await open_send(page, f'/t-back-{bool(typed)}')
        await page.settle()
        if typed:
            dest_box(page).value = typed
        assert await pick(page, 'cache') == HOME
        assert await pick(page, 'flat') == (typed or LORAS) == await pick(page, 'keep')
        assert await pick(page, 'cache') == HOME
        dest_box(page).value = '/workspace/mine'  # typed while the cache layout was on: the user's own
        assert await pick(page, 'keep') == '/workspace/mine'
        dest_box(page).value = typed or LORAS
        await press_in_slot(page.button('Send'))
        await task
        assert sent == [('keep', typed or LORAS)]
    asyncio.run(main())


@pytest.mark.parametrize('own', ['', '/workspace/my-cache'])
def test_the_folder_of_the_last_cache_send_is_not_the_next_ones_for_files(send, own):
    page, sent = send
    config.get().vast_layout = 'cache'

    async def main():
        task = await open_send(page, f'/t-first-{bool(own)}')
        await page.settle()
        if own:
            dest_box(page).value = own
        await press_in_slot(page.button('Send'))
        await task
        assert config.get().vast_cache_dest == own
        page.homes = ['/root/hf']  # the next rental keeps its cache somewhere else
        task = await open_send(page, f'/t-next-{bool(own)}')
        await page.settle()
        assert dest_box(page).value == (own or '/root/hf')
        assert await pick(page, 'keep') == LORAS
        await press_in_slot(page.button('Send'))
        await task
        assert sent == [('cache', own or HOME), ('keep', LORAS)]
        assert json.loads(config.settings_path().read_text())['vast_recent_dests'][0] == LORAS
    asyncio.run(main())


def test_a_cache_never_goes_into_the_folder_for_files_when_hf_home_is_not_known(send):
    page, sent = send
    config.get().vast_layout, page.homes = 'cache', None

    async def main():
        task = await open_send(page, '/t-unknown')
        await page.settle()
        assert dest_box(page).value == ''
        await press_in_slot(page.button('Send'))
        assert not sent and any('Choose where' in str(e) for e in page.errors)
        assert await pick(page, 'keep') == LORAS
        assert await pick(page, 'cache') == ''
        dest_box(page).value = '/workspace/my-cache'
        await press_in_slot(page.button('Send'))
        await task
        assert sent == [('cache', '/workspace/my-cache')]
    asyncio.run(main())


# ---------------------------------------------------------------- paths that are too long for Windows

@pytest.fixture
def long_paths(monkeypatch, tmp_path):
    """In place of Windows' two spellings of one folder: what is not asked for in the long form is not there. The
    library saves files in it by itself. (The CI's Windows allows long paths everywhere: real ones would show nothing.)
    """
    plain, extended = tmp_path / 'plain', tmp_path / 'extended'

    def long_path(path, limit=247):
        return str(path).replace(str(plain), str(extended))
    monkeypatch.setattr(hub, 'long_path', long_path)

    class Library(MemHub):
        def hf_hub_download(self, repo_id, path, *, local_dir, **kw):
            return super().hf_hub_download(repo_id, path, local_dir=Path(long_path(local_dir)), **kw)
    api = Library({'deep/a.txt': b'aaaa', 'deep/er/b.txt': b'bbbb'})
    monkeypatch.setattr(hub, '_fixed_api', api)
    plain.mkdir()
    extended.mkdir()
    return plain, extended, api


@pytest.mark.parametrize('one', [False, True])
def test_a_file_with_a_long_path_counts_as_downloaded(long_paths, one):
    plain, extended, api = long_paths
    fs = hub.open_fs('model', 'u/r')
    entry = hub.Entry('deep/a.txt', False, size=4, raw=True) if one else hub.Entry('deep', True, raw=True)
    fs.download([entry], plain / 'dl')
    assert (extended / 'dl/deep/a.txt').read_bytes() == b'aaaa'
    api.hf_hub_download = lambda *a, **k: ''  # one that is really missing is still an error
    with pytest.raises(RuntimeError, match='1 of 1 file'):
        fs.download([hub.Entry('deep/er/b.txt', False, size=4, raw=True)], plain / 'other')


@pytest.mark.parametrize('kind', ['model', 'bucket'])
def test_a_file_with_a_long_path_is_in_the_zip(long_paths, kind):
    plain, extended, _api = long_paths
    fs = hub.open_fs(kind, 'u/r')
    path, name = fs.download_to_temp([hub.Entry('deep', True, raw=True)], tmp=plain)
    with zipfile.ZipFile(path) as zf:
        assert {n: zf.read(n) for n in zf.namelist()} == {'deep/a.txt': b'aaaa', 'deep/er/b.txt': b'bbbb'}
    assert name == 'deep.zip' and list(extended.iterdir()) == [], 'only the zip stays'
    path, name = fs.download_to_temp([hub.Entry('deep/er/b.txt', False, size=4, raw=True)], tmp=plain)
    assert path.read_bytes() == b'bbbb' and name == 'b.txt'  # the browser gets a path that can be read


def test_a_bucket_file_with_a_long_path_is_copied_to_a_repo(long_paths):
    plain, extended, api = long_paths
    seen = []

    def create_commit(repo_id, ops, **kw):
        for op in ops:
            local = Path(op.path_or_fileobj)
            seen.append((op.path_in_repo, local.read_bytes(), extended in local.parents))
    api.create_commit = create_commit
    hub.open_fs('bucket', 'u/b').copy_to([hub.Entry('deep', True, raw=True)], 'model', 'u/r', 'in', tmp=plain)
    assert sorted(seen) == [('in/deep/a.txt', b'aaaa', True), ('in/deep/er/b.txt', b'bbbb', True)]


def test_a_temp_folder_is_removed_by_its_long_form(monkeypatch, tmp_path):
    asked = []
    monkeypatch.setattr(hub, 'long_path', lambda p, limit=247: asked.append((Path(p), limit)) or str(p))
    folder = tmp_path / (hub.DOWNLOAD_PREFIX + 'x')
    (folder / 'files/deep').mkdir(parents=True)
    hub.cleanup_temp(folder / 'r.zip')
    assert asked == [(folder, 0)] and not folder.exists()


# ---------------------------------------------------------------- one file for two places on the instance

class Library:
    """huggingface_hub on the instance: each download takes a moment and is noted."""

    def __init__(self, files: dict[str, bytes]) -> None:
        self.files, self.calls, self.lock = files, [], threading.Lock()

    def _save(self, path: str, target: Path) -> str:
        with self.lock:
            self.calls.append(path)
        time.sleep(0.02)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self.files[path])
        return str(target)

    def hf_hub_download(self, repo, path, repo_type=None, revision=None, local_dir=None, cache_dir=None):
        return self._save(path, Path(local_dir, *path.split('/')))

    def download_bucket_files(self, bucket_id, files, raise_on_missing_files):
        for path, target in files:
            self._save(path, Path(target))


FILES = {f'split/vae/{n}.bin': bytes([65 + n]) * (n + 1) for n in range(6)}


def runner(tmp_path, kind='model') -> remote_agent.Runner:
    """A whole repo and one of its folders, as the transfer list hands them over."""
    checked = kind != 'bucket'
    whole = [(p, len(c), p, {'sha256': hashlib.sha256(c).hexdigest()} if checked else {}) for p, c in FILES.items()]
    part = [(p, size, p.split('/', 1)[1], sums) for p, size, _rel, sums in whole]
    plan = vast.build_plan([vast.Source(kind, 'u/r'), vast.Source(kind, 'u/r', None, ['split/vae'], ['split/vae'])],
                           'keep', listed={0: whole, 1: part})
    folder = tmp_path / 'job'
    folder.mkdir(exist_ok=True)
    (folder / 'job.json').write_text(json.dumps({
        'id': 'j1', 'dest': str(tmp_path / 'dest'), 'mode': 'keep', 'workers': 4,
        'items': [vast._job_item(i) for i in plan.items]}))
    (folder / 'status.json').unlink(missing_ok=True)
    return remote_agent.Runner(str(folder))


def on_the_instance(tmp_path) -> dict[str, bytes]:
    dest = tmp_path / 'dest'
    return {p.relative_to(dest).as_posix(): p.read_bytes() for p in dest.rglob('*') if p.is_file()}


BOTH = {**FILES, **{p.split('/', 1)[1]: c for p, c in FILES.items()}}


@pytest.mark.parametrize('kind', ['model', 'bucket'])
def test_a_file_for_two_places_is_downloaded_once(tmp_path, kind):
    r, hf = runner(tmp_path, kind), Library(FILES)
    r.transfer(hf, hf)
    assert sorted(hf.calls) == sorted(FILES) and on_the_instance(tmp_path) == BOTH
    assert (r.files_done, r.done_bytes, r.skipped, r.replaced, r.failed) == (12, 2 * 21, 0, 0, [])


def test_the_second_place_after_a_retry(tmp_path):
    first = tmp_path / 'dest/split/vae'
    first.mkdir(parents=True)
    for path, content in FILES.items():
        (tmp_path / 'dest' / path).write_bytes(content)  # there since the run before
    (first / '5.bin').write_bytes(b'xxxxxx')  # another content of the same size: not the file, and not copied on
    r, hf = runner(tmp_path), Library(FILES)
    r.transfer(hf, hf)
    assert hf.calls == ['split/vae/5.bin'] and on_the_instance(tmp_path) == BOTH
    assert (r.files_done, r.skipped, r.replaced) == (12, 5, 1)


def test_a_copy_that_cannot_be_put_in_place_is_not_kept_for_each_try(tmp_path):
    r, hf = runner(tmp_path), Library(FILES)
    r.stop.wait = lambda seconds=0: None  # no pause between the tries
    (tmp_path / 'dest/vae/5.bin/in the way').mkdir(parents=True)
    r.transfer(hf, hf)
    assert [f['file'] for f in r.failed] == ['u/r/split/vae/5.bin'] and r.files_done == 11
    assert len(list(Path(r.staging).rglob('*.incomplete'))) == 1  # as big as the file: four would fill the disk


def test_a_first_place_that_is_gone_again_and_a_full_disk(tmp_path, monkeypatch):
    r, hf = runner(tmp_path), Library(FILES)
    copy = remote_agent.shutil.copyfile

    def gone(src, dst, **kw):
        if src.endswith('0.bin'):
            Path(dst).write_bytes(b'')
            raise FileNotFoundError(src)  # moved away by the user meanwhile
        return copy(src, dst, **kw)
    monkeypatch.setattr(remote_agent.shutil, 'copyfile', gone)
    r.transfer(hf, hf)
    assert sorted(hf.calls) == sorted([*FILES, 'split/vae/0.bin']) and on_the_instance(tmp_path) == BOTH

    # A copy that was cut off is named like the library's own unfinished files: cleared, and counted as progress.
    part = Path(r.copy_of(r.items[-1]))
    assert remote_agent.DEAD_PART.search(part.name) and r.partial_bytes() == part.stat().st_size > 0
    r.set_leftovers_aside()
    assert not part.exists()

    def full(src, dst, **kw):
        Path(dst).write_bytes(b'half')
        raise OSError(errno.ENOSPC, 'No space left on device')
    monkeypatch.setattr(remote_agent.shutil, 'copyfile', full)
    remote_agent.shutil.rmtree(tmp_path / 'dest')
    r = runner(tmp_path)
    r.transfer(hf, hf)
    assert r.disk_full and r.failed and not [p for p in on_the_instance(tmp_path) if 'copy.' in p]
