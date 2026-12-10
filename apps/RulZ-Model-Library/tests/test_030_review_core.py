"""0.3.0 review fixes in the core: the pickle check, pictures through links, the /preview route, the index in the
settings-problem state, a download that ends after "Remove downloaded previews" or close, and notices that come back.
The pickles here are only ever BUILT (bytes), never loaded. No network."""
import asyncio
import os
import sqlite3
import threading
import time

import pytest

from rulz_model_library import civitai, index, picklescan, previews, sources
from rulz_model_library.config import Root, Settings
from rulz_model_library.picklescan import scan, verdict
from rulz_model_library.service import Library
from rulz_model_library.ui import app_page, common

PNG = b'\x89PNG\r\n\x1a\n' + b'\x00' * 40
GOOD = b'\x80\x02ccollections\nOrderedDict\n)R.'  # one clean, expected stream
SHA = 'a' * 64


@pytest.fixture(autouse=True)
def no_real_detection(monkeypatch):
    monkeypatch.setattr(sources, 'detect_roots', lambda s, wsl=True, cancel=None: [])
    monkeypatch.setattr(civitai, '_wait_turn', lambda: None)


def wait_until(cond, timeout=20.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    raise AssertionError('timed out waiting')


def symlink_or_skip(link, target, is_dir=False):
    try:
        os.symlink(str(target), str(link), target_is_directory=is_dir)
    except (OSError, NotImplementedError):
        pytest.skip('this platform or account cannot make symlinks')


# ===================================================================== 1 a broken later stream is not raw data

@pytest.mark.parametrize('tail', [
    b'cfoo\nbar\n)R\xff',       # an unknown reference, then a call, then damage
    b')R\xff\xff',              # a call opcode (REDUCE) before the break
    b')b\xff\xff',              # BUILD before the break
    b'\x93\xff\xff',            # a STACK_GLOBAL whose names cannot be worked out
    b'ctorch\nFloatStorage\n\xff',  # a reference of any kind, even an expected one
])
def test_a_later_stream_with_references_or_calls_that_breaks_is_unknown(tmp_path, tail):
    p = tmp_path / 'm.pt'
    p.write_bytes(GOOD + tail)
    r = scan(p)
    assert r['format'] == 'pickle' and 'cut off or damaged' in r['error']
    assert verdict(r) == 'unknown'


def test_a_later_stream_that_breaks_after_a_dangerous_reference_is_danger(tmp_path):
    p = tmp_path / 'm.pt'
    p.write_bytes(GOOD + b'cos\nsystem\n\xff')
    assert verdict(scan(p)) == 'danger'


@pytest.mark.parametrize('raw', [b'\xff' * 50, b'\x00\x01\x02\x03' * 30, b'(\xff'])
def test_raw_data_that_records_nothing_is_still_the_end_of_the_pickle_part(tmp_path, raw):
    p = tmp_path / 'm.pt'
    p.write_bytes(GOOD + raw)
    r = scan(p)
    assert r['error'] == '' and verdict(r) == 'ok'


def test_a_failed_probe_with_a_call_or_unknown_reference_is_not_a_non_pickle(tmp_path):
    for name, body in (('call.bin', b'cfoo\nbar\n)R\xff' + b'\x00' * 200), ('call2.bin', b')R\xff' + b'\x00' * 200)):
        p = tmp_path / name
        p.write_bytes(body)  # no PROTO byte (protocol 0/1), breaks after a reference or call
        r = scan(p)
        assert r['format'] == 'pickle' and verdict(r) == 'unknown', name
    p = tmp_path / 'random.bin'
    p.write_bytes(b'\xff' * 200)
    assert scan(p)['format'] == 'not-pickle' and verdict(scan(p)) == 'ok'


# ===================================================================== 2 a long first value does not hide the file

def test_a_probe_that_fails_on_the_first_64_kib_is_scanned_again_with_the_full_budget(tmp_path, monkeypatch):
    big = b'a' * 100_000
    body = b'X' + len(big).to_bytes(4, 'little') + big + b'cos\nsystem\n)R.'  # protocol 1: no PROTO byte
    p = tmp_path / 'long.bin'
    p.write_bytes(body)
    real = picklescan._probe
    sizes = []

    def probe(data):
        sizes.append(len(data))
        if len(data) <= picklescan.PROBE_BYTES:
            return 'bad', picklescan._Acc()  # a probe that fails near the length header of the long first value
        return real(data)

    monkeypatch.setattr(picklescan, '_probe', probe)
    r = scan(p)
    assert r['format'] == 'pickle' and r['dangerous'] == ['os.system'] and verdict(r) == 'danger'
    assert max(sizes) == len(body)


def test_random_bin_files_stay_cheap(tmp_path, monkeypatch):
    p = tmp_path / 'random.bin'
    p.write_bytes(b'\xff' * (picklescan.PROBE_BYTES * 3))  # the first byte is no opcode
    real = picklescan._probe
    sizes = []
    monkeypatch.setattr(picklescan, '_probe', lambda d: (sizes.append(len(d)), real(d))[1])
    assert scan(p)['format'] == 'not-pickle'
    assert sizes == [picklescan.PROBE_BYTES]  # nothing more was read


def test_a_file_over_the_budget_that_is_still_undecided_is_unknown(tmp_path, monkeypatch):
    monkeypatch.setattr(picklescan, 'PROBE_BYTES', 1000)
    monkeypatch.setattr(picklescan, 'MAX_BYTES', 70_000)
    big = b'a' * 200_000
    p = tmp_path / 'huge.bin'
    p.write_bytes(b'X' + len(big).to_bytes(4, 'little') + big + b'cos\nsystem\n)R.')
    r = scan(p)
    assert r['format'] == 'pickle' and r['error'] and verdict(r) == 'unknown'


# ===================================================================== 3 pictures through links

def test_a_linked_local_picture_is_not_listed(tmp_path):
    other = tmp_path / 'other'
    other.mkdir()
    (other / 'secret.png').write_bytes(PNG)
    models = tmp_path / 'models'
    models.mkdir()
    m = models / 'a.safetensors'
    m.write_bytes(b'x')
    symlink_or_skip(models / 'a.png', other / 'secret.png')
    (models / 'a.jpg').write_bytes(PNG)
    assert [os.path.basename(x) for x in previews.local_candidates(str(m))] == ['a.jpg']


def test_linked_run_pictures_and_folders_are_not_listed(tmp_path):
    outside = tmp_path / 'outside'
    outside.mkdir()
    (outside / 'x.png').write_bytes(PNG)
    job = tmp_path / 'job'
    (job / 'samples').mkdir(parents=True)
    (job / 'probes').mkdir()
    (job / 'samples' / 's1.png').write_bytes(PNG)
    symlink_or_skip(job / 'samples' / 'link.png', outside / 'x.png')
    symlink_or_skip(job / 'probes' / 'linked-dir', outside, is_dir=True)
    (job / 'probes' / 'real').mkdir()
    (job / 'probes' / 'real' / 'p1.png').write_bytes(PNG)
    got = sorted(os.path.basename(x) for x in previews.run_samples({'job_dir': str(job)}))
    assert got == ['p1.png', 's1.png']


def test_a_linked_samples_folder_is_not_entered(tmp_path):
    outside = tmp_path / 'outside'
    outside.mkdir()
    (outside / 'x.png').write_bytes(PNG)
    job = tmp_path / 'job'
    job.mkdir()
    symlink_or_skip(job / 'samples', outside, is_dir=True)
    assert previews.run_samples({'job_dir': str(job)}) == []


# ===================================================================== 4 the route sends the bytes it checked

class RouteLibrary:
    def __init__(self, path, swap=None):
        self.path, self.swap, self.keys = path, swap, []

    def preview_file(self, key, n):
        self.keys.append((key, n))
        if self.swap:
            self.swap()  # the file is replaced after the library checked it
        return (str(self.path), 'image/png') if n == 0 else None


def run_route(lib, urls):
    from nicegui.testing import user_simulation

    async def go():
        out = []
        async with user_simulation() as user:
            app_page.register_preview_route(lib)
            for u in urls:
                out.append(await user.http_client.get(u))
        return out

    return asyncio.run(go())


def test_the_registered_route_serves_a_picture_for_a_key_with_special_characters(tmp_path):
    pic = tmp_path / 'p.png'
    pic.write_bytes(PNG)
    lib = RouteLibrary(pic)
    key = r'win:C:\models\a&b%20c #1.pt'
    (r,) = run_route(lib, [common.preview_url(key, 0, 3)])
    assert r.status_code == 200 and r.content == PNG and r.headers['content-type'] == 'image/png'
    assert r.headers['x-content-type-options'] == 'nosniff' and 'private' in r.headers['cache-control']
    assert lib.keys == [(key, 0)]  # the key arrived as sent, not cut at & or decoded twice


def test_the_registered_route_answers_404_not_500(tmp_path):
    pic = tmp_path / 'p.png'
    pic.write_bytes(PNG)
    lib = RouteLibrary(pic)
    r1, r2, r3 = run_route(lib, ['/preview/abc?key=x', '/preview/1?key=x', '/preview/-1?key=x'])
    assert (r1.status_code, r2.status_code, r3.status_code) == (404, 404, 404)
    gone = RouteLibrary(tmp_path / 'vanished.png')
    (r4,) = run_route(gone, ['/preview/0?key=x'])
    assert r4.status_code == 404


def test_a_picture_swapped_for_something_else_after_the_check_is_not_sent(tmp_path):
    pic = tmp_path / 'p.png'
    pic.write_bytes(PNG)
    lib = RouteLibrary(pic, swap=lambda: pic.write_text('<html>secret</html>'))
    (r,) = run_route(lib, ['/preview/0?key=x'])
    assert r.status_code == 404
    pic.write_bytes(PNG + b'\x00' * 50)
    big = RouteLibrary(pic, swap=lambda: pic.write_bytes(PNG + b'\x00' * (previews.MAX_SERVE + 1)))
    (r2,) = run_route(big, ['/preview/0?key=x'])
    assert r2.status_code == 404


def test_read_picture_checks_size_and_magic_on_the_open_handle(tmp_path, monkeypatch):
    p = tmp_path / 'p.png'
    p.write_bytes(PNG)
    assert previews.read_picture(p) == (PNG, 'image/png')
    p.write_text('hello')
    assert previews.read_picture(p) is None
    assert previews.read_picture(tmp_path / 'gone.png') is None
    p.write_bytes(PNG)
    monkeypatch.setattr(previews, 'MAX_SERVE', 10)
    assert previews.read_picture(p) is None


# ===================================================================== libraries for 5, 7 and 8

@pytest.fixture
def libs(tmp_path):
    made = []

    def make(roots=(), data='data', **kw):
        lib = Library(Settings(roots=list(roots), hash_auto=False, **kw), data_dir=tmp_path / data)
        made.append(lib)
        return lib

    yield make
    for lib in made:
        lib.close()


# ===================================================================== 5 a linked previews folder

def test_a_linked_previews_folder_is_never_emptied_or_written(libs, tmp_path):
    outside = tmp_path / 'elsewhere'
    outside.mkdir()
    victim = outside / (SHA + '.png')
    victim.write_bytes(PNG)
    lib = libs()
    data = tmp_path / 'data'
    symlink_or_skip(data / 'previews', outside, is_dir=True)
    assert lib.preview_cache_info() == {'count': 0, 'bytes': 0}
    with pytest.raises(ValueError, match='link'):
        lib.remove_downloaded_previews()
    assert victim.exists()

    class NoNetwork:
        def open(self, req, timeout=None):
            raise AssertionError('no request may be made')

    with pytest.raises(previews.PreviewError):
        previews.download_civitai_preview('https://civitai.com/x/p.jpg', data, 'b' * 64, opener=NoNetwork())
    assert sorted(os.listdir(outside)) == [SHA + '.png']
    assert previews.civitai_preview_path(data, SHA).is_file() is False  # a linked folder is not a cache


# ===================================================================== 6 the index in the settings-problem state

def tables(path):
    c = sqlite3.connect(str(path))
    try:
        return {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    finally:
        c.close()


def test_an_index_opened_without_repair_does_not_create_pickle_scans(tmp_path):
    # (the base schema is still created with repair=False, as before 0.3.0; only the new table is not)
    path = tmp_path / 'index.sqlite'
    c = sqlite3.connect(str(path))
    c.executescript(index.SCHEMA_BASE)  # an index as 0.2.2 made it
    c.commit()
    c.close()
    assert 'pickle_scans' not in tables(path)
    ix = index.Index(path, repair=False)
    assert ix.pickle_map() == {}
    ix.put_pickle('win:C:\\a.pt', 1, 1.0, 'ok', {'format': 'pickle'})
    assert ix.clear_unchecked_pickle() == 0 and ix.prune_pickle() == 0
    ix.close()
    assert 'pickle_scans' not in tables(path)
    ix2 = index.Index(path)  # a normal open migrates it
    ix2.put_pickle('win:C:\\a.pt', 1, 1.0, 'ok', {'format': 'pickle'})
    assert 'win:C:\\a.pt' in ix2.pickle_map()
    ix2.close()
    assert 'pickle_scans' in tables(path)


# ===================================================================== 7 a download that ends after remove or close

class Resp:
    status = 200

    def __init__(self, data):
        self.data, self.headers = data, {'Content-Length': str(len(data))}

    def getcode(self):
        return 200

    def read(self, n=-1):
        d, self.data = self.data[:n], self.data[n:]
        return d

    def close(self):
        pass


class SlowOpener:
    def __init__(self):
        self.entered, self.release = threading.Event(), threading.Event()

    def open(self, req, timeout=None):
        self.entered.set()
        self.release.wait(20)
        return Resp(PNG)


def slow_lib(libs, tmp_path, make_st, monkeypatch, wait_entered=True):
    make_st(tmp_path / 'models' / 'a.safetensors')
    models = tmp_path / 'models'
    lib = libs([Root(id='m', label='m', side='win', path=str(models), kind='custom')], civitai_previews=True)
    lib.rescan()
    wait_until(lambda: not lib.scan_status()['running'])
    lib.start_hashing()
    wait_until(lambda: not lib.hash_status()['running'])
    monkeypatch.setattr(civitai, 'fetch', lambda sha: {
        'model': 'Style', 'version': 'v1', 'base_model': 'SDXL', 'url': 'https://civitai.com/models/1',
        'type': 'LORA', 'trained_words': [], 'preview_url': 'https://image.civitai.com/x/width=450/p.jpeg',
        'preview_nsfw': 1, 'checked_at': time.time()})
    op = SlowOpener()
    real = previews.download_civitai_preview
    monkeypatch.setattr(previews, 'download_civitai_preview',
                        lambda url, folder, sha, opener=None, guard=None: real(url, folder, sha, opener=op, guard=guard))
    k = 'win:' + str(models / 'a.safetensors')
    lib.civitai_lookup(k)
    if wait_entered:
        assert op.entered.wait(10)
    return lib, op, k


def test_a_download_in_flight_is_dropped_when_the_downloaded_previews_are_removed(libs, tmp_path, make_st,
                                                                                 monkeypatch):
    lib, op, k = slow_lib(libs, tmp_path, make_st, monkeypatch)
    lib.remove_downloaded_previews()
    op.release.set()
    wait_until(lambda: lib._pv_thread is None)
    cache = tmp_path / 'data' / 'previews'
    assert not cache.exists() or os.listdir(cache) == []
    assert lib.preview_list(k) == []


def test_a_queued_picture_is_dropped_when_the_previews_are_removed_during_the_pacing_wait(
        libs, tmp_path, make_st, monkeypatch):
    waiting, go = threading.Event(), threading.Event()

    def turn():
        if threading.current_thread().name == 'ml-previews':
            waiting.set()
            go.wait(20)

    monkeypatch.setattr(civitai, '_wait_turn', turn)
    lib, op, k = slow_lib(libs, tmp_path, make_st, monkeypatch, wait_entered=False)
    assert waiting.wait(10)  # the worker holds the item and waits for its turn
    lib.remove_downloaded_previews()
    go.set()
    op.release.set()
    wait_until(lambda: lib._pv_thread is None)
    assert not op.entered.is_set()  # nothing was even requested
    cache = tmp_path / 'data' / 'previews'
    assert not cache.exists() or os.listdir(cache) == []


def test_a_download_in_flight_is_dropped_when_the_library_closes(libs, tmp_path, make_st, monkeypatch):
    lib, op, k = slow_lib(libs, tmp_path, make_st, monkeypatch)
    threading.Timer(0.3, op.release.set).start()
    lib.close()
    time.sleep(0.5)
    cache = tmp_path / 'data' / 'previews'
    assert not cache.exists() or os.listdir(cache) == []


# ===================================================================== 8 a closed notice shows again when it returns

def test_a_closed_notes_problem_shows_again_when_it_comes_back(libs):
    lib = libs()
    status = {'state': 'damaged', 'detail': 'x', 'read_only': True, 'backup_ok': False}
    lib._notes.status = lambda: dict(status)
    assert [n['id'] for n in lib.notices()] == ['notes-problem']
    lib.dismiss_notice('notes-problem')
    assert lib.notices() == []
    status['read_only'] = False  # fixed
    assert lib.notices() == []
    status['read_only'] = True  # a new problem
    assert [n['id'] for n in lib.notices()] == ['notes-problem']


def test_a_closed_rebuild_failed_notice_shows_again_for_a_later_failure(libs):
    lib = libs()
    lib._rebuild_failed = 'it was locked'
    assert [n['id'] for n in lib.notices()] == ['index-rebuild-failed']
    lib.dismiss_notice('index-rebuild-failed')
    assert lib.notices() == []
    lib._rebuild_failed = ''
    assert lib.notices() == []
    lib._rebuild_failed = 'locked again'
    assert [n['id'] for n in lib.notices()] == ['index-rebuild-failed']


def test_the_page_forgets_a_closed_notice_that_is_gone(monkeypatch):
    from nicegui import ui
    from nicegui.testing import user_simulation
    from test_ui_actions import _page
    from test_030_wiring_ui import WiringLibrary

    async def go():
        lib = WiringLibrary()
        lib.extra_notices = [{'id': 'notes-problem', 'kind': 'warn', 'state': 'damaged', 'detail': 'x',
                              'backup_ok': False}]
        async with user_simulation() as user:
            h = await _page(user, lib)
            page = h['page']
            page._close_notice('notes-problem')
            assert 'notes-problem' in page._hidden_notices
            lib.extra_notices = []  # fixed
            page._render_notices()
            assert 'notes-problem' not in page._hidden_notices
            lib.extra_notices = [{'id': 'notes-problem', 'kind': 'warn', 'state': 'damaged', 'detail': 'y',
                                  'backup_ok': False}]
            page._render_notices()
            assert any('read-only until this is fixed' in (e.text or '')
                       for e in user.client.layout.descendants() if isinstance(e, ui.label))
            h['client'].__exit__(None, None, None)

    asyncio.run(go())
