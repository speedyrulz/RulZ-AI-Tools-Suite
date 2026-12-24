"""0.13.5: one listing of a folder for a whole plan, sample pictures of the wanted steps only, a rescan that changes
nothing leaves the library view alone, closing during a scan, the start rescan and the launchers' install check. The
plans say what they said before, and a real file action still looks at the disk itself."""
import asyncio
import importlib
import os
import random
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from nicegui import ui
from nicegui.testing import user_simulation

from rulz_model_library import batch, depcheck, fsops, inbox, main, service, sources
from rulz_model_library.config import Root, Settings
from rulz_model_library.index import Index
from rulz_model_library.service import Library
from test_090_ui import Lib90 as FakeLibrary90, _page, run_with, texts, until

APP = Path(__file__).resolve().parents[1]


def wait_until(cond, timeout=30.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    raise AssertionError('timed out waiting')


@pytest.fixture(autouse=True)
def no_real_detection(monkeypatch):
    monkeypatch.setattr(sources, 'detect_roots', lambda s, wsl=True, cancel=None: [])


@pytest.fixture
def libs(tmp_path):
    made = []

    def make(folder):
        lib = Library(Settings(roots=[Root('win-a', 'A', 'win', str(folder), 'custom')], hash_auto=False),
                      data_dir=tmp_path / 'data')
        made.append(lib)
        return lib

    yield make
    for lib in made:
        lib.close()


def scan(lib):
    lib.rescan()
    wait_until(lambda: not lib.scan_status()['running'])


# ---------------------------------------------------------------- side files from one listing

def test_side_files_from_an_index_are_those_of_a_fresh_look(tmp_path):
    rnd = random.Random(5)
    stems = ['a', 'ab', 'a.b', 'A', 'x-1', 'x', 'ü', 'z [1]']
    ends = ['.safetensors', '.gguf', '.pt', '.preview.png', '.png', '.json', '.civitai.info', '.txt', '', '.PNG']
    d = tmp_path / 'm'
    d.mkdir()
    for s in stems:
        for e in ends:
            if rnd.random() < 0.6:
                (d / (s + e)).write_bytes(b'x')
    (d / 'x.yaml').mkdir()
    index = fsops.FolderIndex(str(d))
    whole = fsops.folder_entries(str(d))
    seen = 0
    for n in sorted(os.listdir(d)):
        p = str(d / n)
        fresh = fsops.side_files(p)
        assert fsops.side_files(p, index) == fresh == fsops.side_files(p, whole), n
        seen += bool(fresh[0])
    assert seen  # some file did have side files


# ---------------------------------------------------------------- the batch plan

@pytest.fixture
def folder(tmp_path, make_st):
    a = tmp_path / 'models'
    for i in range(6):
        make_st(a / ('m%d.safetensors' % i), {'w': ('F32', [4 + i])}, {'n': str(i)})
        (a / ('m%d.preview.png' % i)).write_bytes(b'png')
    make_st(a / 'sub' / 's.safetensors', {'w': ('F32', [40])})
    return a


def count_listings(monkeypatch):
    calls = []
    real = fsops.folder_entries
    monkeypatch.setattr(fsops, 'folder_entries', lambda f, start='': calls.append(str(f)) or real(f, start))
    return calls


def test_the_batch_plan_lists_each_folder_once_and_says_the_same(libs, folder, monkeypatch):
    lib = libs(folder)
    scan(lib)
    keys = sorted(r['key'] for r in lib._index.all_files())
    assert len(keys) == 7
    os.remove(folder / 'm3.safetensors')  # refused by both ways, with the same words
    with monkeypatch.context() as m:
        m.setattr(batch, '_win_dry_runs', lambda *a: {})
        one_by_one = lib.plan_batch(keys)
    calls = count_listings(monkeypatch)
    together = lib.plan_batch(keys)
    assert together == one_by_one
    assert sorted(calls) == sorted([str(folder), str(folder / 'sub')])


def test_the_batch_itself_looks_at_the_folder_for_every_file(libs, folder, monkeypatch):
    lib = libs(folder)
    scan(lib)
    keys = ['win:' + str(folder / ('m%d.safetensors' % i)) for i in range(3)]
    fp = lib.plan_batch(keys)['fingerprint']
    given = []
    real = fsops.hold

    def hold(*a, **kw):
        dry, listings = a[10] if len(a) > 10 else kw.get('dry'), a[14] if len(a) > 14 else kw.get('listings')
        given.append((bool(dry), listings is not None))
        return real(*a, **kw)

    monkeypatch.setattr(fsops, 'hold', hold)
    lib.delete_many(keys, fingerprint=fp)
    wait_until(lambda: not lib.action_status()['running'])
    assert lib.action_status()['last']['ok'], lib.action_status()
    assert (False, False) in given and (False, True) not in given  # a real hold never gets a listing
    for i in range(3):
        assert not (folder / ('m%d.safetensors' % i)).exists() and not (folder / ('m%d.preview.png' % i)).exists()


def test_a_real_hold_ignores_a_listing_it_is_given(folder, tmp_path):
    p = str(folder / 'm0.safetensors')
    st = os.stat(p)
    req = {'op': 'hold', 'path': p, 'roots': [str(folder)], 'side': 'win', 'root_id': 'r',
           'expect_size': st.st_size, 'expect_mtime': st.st_mtime,
           'holding': str(tmp_path / 'holding-win')}
    old = {str(folder): fsops.FolderIndex(str(folder))}
    (folder / 'm0.json').write_text('{}')  # new since that listing
    fsops.run_op(req, listings=old)
    assert not (folder / 'm0.json').exists()


# ---------------------------------------------------------------- the inbox plan

class Poller:
    def __init__(self):
        self.looks, self.fail = 0, False

    def is_ready(self, path, size, mtime):
        return True

    def look(self):
        self.looks += 1
        return None if self.fail else {'listing': self.looks}

    def fresh_problem(self, path, listing=None):
        if listing is None:
            listing = self.look()
        return '' if listing is not None else 'The Downloads folder cannot be read.'


def test_an_inbox_plan_looks_at_downloads_once_and_a_single_check_every_time():
    class Lib:
        _inbox_poller = Poller()

        class _index:
            @staticmethod
            def get(key):
                return {'key': key, 'root_id': inbox.ROOT_ID, 'path': key, 'size': 1, 'mtime': 1.0}

    lib, look = Lib(), inbox.Look()
    for k in 'abc':
        assert inbox._ready_row(lib, k, look)[1] == ''
    assert lib._inbox_poller.looks == 1
    for k in 'abc':  # what run_moves does before each move
        assert inbox._ready_row(lib, k)[1] == ''
    assert lib._inbox_poller.looks == 4
    lib._inbox_poller.fail = True
    assert inbox._ready_row(lib, 'a', inbox.Look()) == (None, 'The Downloads folder cannot be read.')


# ---------------------------------------------------------------- the runs view

def test_only_the_sample_pictures_of_the_wanted_steps_are_opened(tmp_path, monkeypatch):
    s = tmp_path / 'samples'
    s.mkdir()
    for step in range(0, 1000, 50):
        for i in (1, 0):
            (s / ('step%06d_%d.png' % (step, i))).write_bytes(b'\x89PNG\r\n\x1a\n' + b'\0' * 32)
    everything = batch._samples_by_step(str(tmp_path), set(range(1000)))
    assert len(everything) == 20
    assert batch._samples_by_step(str(tmp_path), {100, 150, 7, None}) == {k: everything[k] for k in (100, 150)}
    monkeypatch.setattr(os, 'scandir', None)
    monkeypatch.setattr(os, 'listdir', None)
    assert batch._samples_by_step(str(tmp_path), set()) == {}


# ---------------------------------------------------------------- a rescan that changes nothing, closing

def test_a_workflow_folder_known_to_be_scanned_does_not_change_the_index(tmp_path):
    index = Index(tmp_path / 'i.sqlite')
    try:
        index.set_workflow_scanned('f', 'win', True)
        before = index.revision
        index.set_workflow_scanned('f', 'win', True)
        assert index.revision == before
        index.set_workflow_scanned('f', 'wsl', True)
        assert index.revision > before
        before = index.revision
        index.set_workflow_scanned('f', 'wsl', False)
        assert index.revision > before
    finally:
        index.close()


@pytest.mark.parametrize('how', ['close', 'cancel'])
def test_closing_during_a_scan_does_not_link_the_runs_but_a_cancel_does(libs, folder, monkeypatch, how):
    lib = libs(folder)
    linked, at, go = [], threading.Event(), threading.Event()
    monkeypatch.setattr(Library, '_relink', lambda self: linked.append(1))

    def held(*a, **kw):
        at.set()
        go.wait(20)
        return False

    monkeypatch.setattr(service.scan, 'scan_root', held)
    lib.rescan()
    assert at.wait(20)
    if how == 'close':
        lib._shutdown.set()
    lib._scan_cancel.set()
    go.set()
    wait_until(lambda: not lib.scan_status()['running'])
    assert linked == ([] if how == 'close' else [1])


# ---------------------------------------------------------------- the start rescan

class FakeLibrary:
    """rescan() answers what `answers` says: True, False (a scan runs), or a refusal."""
    closed = False

    def __init__(self, *answers, problem=False):
        self.answers, self.problem, self.calls, self.done = list(answers), problem, 0, threading.Event()

    def settings_status(self):
        return {'problem': self.problem}

    def rescan(self):
        self.calls += 1
        answer = self.answers.pop(0)
        if answer == 'refused':
            raise ValueError('A file action is running: scan when it has finished.')
        if answer:
            self.done.set()
        return answer


def test_the_start_rescan_comes_later_and_is_tried_until_it_starts(monkeypatch):
    monkeypatch.setattr(main, 'RESCAN_RETRY', 0.02)
    lib = FakeLibrary(True)
    timer = main.start_rescan(lib, 0.1)
    assert timer.daemon and lib.calls == 0
    assert lib.done.wait(10) and lib.calls == 1

    lib = FakeLibrary('refused', False, 'refused', True)
    main.start_rescan(lib, 0)
    assert lib.done.wait(10)
    time.sleep(0.2)
    assert lib.calls == 4

    lib = FakeLibrary(problem=True)  # settings that were not read: nothing is scanned in this run
    main.start_rescan(lib, 0).join(10)
    time.sleep(0.1)
    assert lib.calls == 0


def test_a_scan_of_one_part_does_not_stand_in_for_the_start_rescan(libs, folder, monkeypatch):
    monkeypatch.setattr(main, 'RESCAN_RETRY', 0.05)
    lib = libs(folder)
    at, go = threading.Event(), threading.Event()

    def held(self, ids):
        at.set()
        go.wait(20)
        with self._lock:
            self._scan['running'] = False

    monkeypatch.setattr(Library, '_workflow_scan_worker', held)
    lib.rescan(workflow_ids=['w'])
    assert at.wait(20)
    main.start_rescan(lib, 0).join(10)
    assert lib._index.all_files() == []
    go.set()
    wait_until(lambda: len(lib._index.all_files()) == 7)
    wait_until(lambda: not lib.scan_status()['running'])


def test_a_start_rescan_after_the_close_does_nothing(libs, folder):
    lib = libs(folder)
    lib.close()
    main.start_rescan(lib, 0).join(10)
    assert not lib.scan_status()['running'] and lib._scan_thread is None


# ---------------------------------------------------------------- the launchers' install check

def _dist(root, name, requires=()):
    info = root / f'{name}-1.0.dist-info'
    info.mkdir()
    lines = ['Metadata-Version: 2.1', f'Name: {name}', 'Version: 1.0'] + [f'Requires-Dist: {r}' for r in requires]
    (info / 'METADATA').write_text('\n'.join(lines) + '\n', encoding='utf-8')


@pytest.fixture
def site(tmp_path, monkeypatch):
    """A fake library 'fakelib' that needs 'fakedep'."""
    monkeypatch.syspath_prepend(str(tmp_path))
    (tmp_path / 'fakelib.py').write_text('', encoding='utf-8')
    _dist(tmp_path, 'fakelib', ['fakedep>=1', 'extra-only; extra == "x"'])
    _dist(tmp_path, 'fakedep')
    importlib.invalidate_caches()
    return tmp_path


def _complete():
    # Python keeps a folder's listing until its modified time changes: two changes in one clock tick look like none.
    # (The start scripts run the check once per process, so the app never sees that.)
    importlib.invalidate_caches()
    return depcheck._libraries_complete(('fakelib',), ('fakelib',))


def test_the_check_passes_an_install_and_notices_what_pip_can_repair(site):
    assert _complete() is True
    # Python keeps a folder's package list until the folder's time changes, and two changes can fall in one tick of the
    # Windows clock. The app checks once per process, so only this test needs the fresh look.
    shutil.rmtree(site / 'fakedep-1.0.dist-info')  # a package the library needs
    importlib.invalidate_caches()
    assert _complete() is False
    _dist(site, 'fakedep')
    importlib.invalidate_caches()
    assert _complete() is True
    (site / 'fakelib.py').unlink()
    (site / 'fakelib').mkdir()  # an interrupted uninstall leaves an empty folder: that is not the library
    importlib.invalidate_caches()
    assert _complete() is False


def test_the_check_reads_the_versions_and_leaves_the_tray_packages_out():
    lines = ['nicegui>=4.0,<5', 'pillow>=10', 'pystray>=0.19', '# a comment']
    have = {'nicegui': '4.2.0'}
    assert depcheck.problem(lines, have.get, lambda: True) is None
    assert 'nicegui' in depcheck.problem(lines, {}.get, lambda: True)
    assert '<5' in depcheck.problem(lines, {'nicegui': '5.0'}.get, lambda: True)
    assert 'missing' in depcheck.problem(lines, have.get, lambda: False)


def test_this_install_passes_without_importing_nicegui():
    code = 'import sys; from rulz_model_library import depcheck; print(depcheck.main(), "nicegui" in sys.modules)'
    done = subprocess.run([sys.executable, '-c', code], cwd=str(APP), capture_output=True, text=True, timeout=120)
    assert done.stdout.strip() == '0 False', done.stdout + done.stderr


@pytest.mark.parametrize('name', ['start-linux.sh', 'start-windows.bat'])
def test_the_launchers_use_the_check(name):
    raw = (APP / name).read_bytes().decode('utf-8')
    check, slow = '-m rulz_model_library.depcheck', '-c "import nicegui"'
    assert raw.count(check) == raw.count(slow) == 1
    assert raw.index(check) < raw.index('install -r requirements.txt') < raw.index(slow)  # only when pip failed
    assert raw.count('\r\n') == (raw.count('\n') if name.endswith('.bat') else 0)


# ---------------------------------------------------------------- the page: hidden and unchanged lists

def test_the_holding_list_is_counted_at_page_open_and_drawn_when_opened():
    async def go():
        lib = FakeLibrary90()
        lib._held = [{'id': 'a', 'entry': 'x', 'size': 5, 'state': 'held', 'held_at': 1.0, 'reason': 'delete',
                      'files': [{'name': 'a.st', 'orig_path': 'C:\\a.st'}]}]
        async with user_simulation() as user:
            h = await _page(user, lib)
            page = h['page']
            tab = page.holding_tab
            await until(lambda: tab._was_read)
            assert len(tab.entries) == 1
            assert not list(tab._list_box.descendants())
            page._switch_tab('holding')
            assert 'a.st' in texts(tab._list_box)  # at once, from the last read
            ids = [e.id for e in tab._list_box.descendants()]
            await asyncio.sleep(0.2)
            assert [e.id for e in tab._list_box.descendants()] == ids  # and the new read changed nothing
            h['client'].__exit__(None, None, None)

    asyncio.run(go())


def test_the_runs_are_drawn_again_only_when_one_differs():
    async def go():
        lib = FakeLibrary90()
        async with user_simulation() as user:
            h = await _page(user, lib)
            page, drawn = h['page'], []
            tab = page.runs_tab
            real = tab.render
            tab.render = lambda: (drawn.append(1), real())
            page._switch_tab('runs')
            await until(lambda: drawn)
            assert any('No run with' in t for t in texts(tab._box))  # an empty list is drawn the first time too
            lib.runs = [run_with(3)]
            page._switch_tab('library')
            page._switch_tab('runs')
            await until(lambda: len(drawn) == 2)
            box = next(e for e in tab._box.descendants() if isinstance(e, ui.checkbox))
            box.set_value(False)
            for _ in range(2):
                page._switch_tab('library')
                page._switch_tab('runs')
                await until(lambda: not tab._reading)
            assert len(drawn) == 2 and box.value is False
            tab.refresh(True)  # the Refresh button
            await until(lambda: len(drawn) == 3)
            assert len(drawn) == 3 and len(tab.kept['r1']) == 2
            h['client'].__exit__(None, None, None)

    asyncio.run(go())
