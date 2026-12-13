"""Audit fixes in the core service: pickle verdict versioning (B32) and re-stat (B20), serialised relink (B21),
hash errors bound to the attempt's size/mtime (B22), run_samples speed and the preview list cache (B14), Civitai
nsfw words (B19), notes backup cache (B24), Civitai read cap and redirects (B27), WSL path case (B28)."""
import io
import json
import os
import threading
import time
import urllib.error
import urllib.request

import pytest

from rulz_model_library import civitai, index, notes, picklescan, previews, runs, service, sources
from rulz_model_library.config import Root, Settings
from rulz_model_library.service import Library

PNG = b'\x89PNG\r\n\x1a\n' + b'\x00' * 40
PAD = b'\x00' * (1024 * 1024 + 16)  # files under 1 MiB are taken for configs and not listed


def wait_until(cond, timeout=20.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    raise AssertionError('timed out waiting')


def scan_and_wait(lib):
    lib.rescan(None)
    wait_until(lambda: not lib.scan_status()['running'])


def key_of(path):
    return 'win:' + str(path)


def root(tmp_path, name='models', kind='custom'):
    folder = tmp_path / name
    folder.mkdir(exist_ok=True)
    return Root(id=name, label=name, side='win', path=str(folder), kind=kind)


@pytest.fixture(autouse=True)
def no_real_detection(monkeypatch):
    monkeypatch.setattr(sources, 'detect_roots', lambda s, wsl=True, cancel=None: [])
    monkeypatch.setattr(civitai, '_wait_turn', lambda: None)


@pytest.fixture
def libs(tmp_path):
    made = []

    def make(roots, data='data', **kw):
        lib = Library(Settings(roots=roots, hash_auto=False, **kw), data_dir=tmp_path / data)
        made.append(lib)
        return lib

    yield make
    for lib in made:
        lib.close()


def pickle_lib(libs, tmp_path):
    (tmp_path / 'models').mkdir(exist_ok=True)
    p = tmp_path / 'models' / 'fine.ckpt'
    p.write_bytes(b'\x80\x02ccollections\nOrderedDict\n)Rq\x00.' + PAD)
    lib = libs([root(tmp_path)])
    scan_and_wait(lib)
    k = key_of(p)
    wait_until(lambda: (lib.file(k)['pickle'] or {}).get('state') == 'checked')
    wait_until(lambda: lib._pickle_thread is None)
    return lib, k, p


# ---- B32: the pickle verdict is tied to the scanner's rules version
# (fails on the old code: put_pickle has no rules argument, and a row is trusted whatever rules made it)

def test_b32_a_verdict_made_by_other_rules_is_checked_again(libs, tmp_path, monkeypatch):
    lib, k, p = pickle_lib(libs, tmp_path)
    assert lib._pickle_candidates(set()) == []  # made by the current rules: not checked again
    monkeypatch.setattr(picklescan, 'RULES_VERSION', 99, raising=False)  # the scanner got new rules
    assert [r['key'] for r in lib._pickle_candidates(set())] == [k]
    lib._index._bump()  # the page cache is rebuilt
    assert (lib.file(k)['pickle'] or {}).get('state') == 'pending'  # and it is not shown as checked meanwhile


def test_b32_an_old_row_without_a_version_is_rechecked(libs, tmp_path):
    lib, k, p = pickle_lib(libs, tmp_path)
    row = lib._index.get(k)
    # a 0.3.0 row: no rules version stored
    lib._index.put_pickle(k, row['size'], row['mtime'], 'ok', {'format': 'zip', 'expected': [], 'dangerous': []})
    assert lib._index.pickle_map()[k]['rules'] is None
    assert [r['key'] for r in lib._pickle_candidates(set())] == [k]
    lib._start_pickle_check()
    wait_until(lambda: lib._index.pickle_map()[k]['rules'] is not None)
    assert lib._pickle_candidates(set()) == []


# ---- B20: no verdict for a file that changed while it was read

def test_b20_a_file_changed_during_the_scan_gets_no_verdict(libs, tmp_path, monkeypatch):
    p = tmp_path / 'models'
    p.mkdir()
    f = p / 'fine.ckpt'
    f.write_bytes(b'\x80\x02ccollections\nOrderedDict\n)Rq\x00.' + PAD)
    real = picklescan.scan

    def scan(path):
        res = real(path)
        os.utime(path, (time.time() + 500, time.time() + 500))  # the file changes while it is read
        return res

    monkeypatch.setattr(picklescan, 'scan', scan)
    lib = libs([root(tmp_path)])
    scan_and_wait(lib)
    wait_until(lambda: lib._pickle_thread is None)
    assert key_of(f) not in lib._index.pickle_map()


# ---- B21: one relink calculation at a time

def test_b21_relink_runs_do_not_overlap(libs, tmp_path, monkeypatch):
    lib = libs([root(tmp_path)])
    state = {'now': 0, 'max': 0}
    guard = threading.Lock()

    def link(files, all_runs):
        with guard:
            state['now'] += 1
            state['max'] = max(state['max'], state['now'])
        time.sleep(0.15)
        with guard:
            state['now'] -= 1
        return {}

    monkeypatch.setattr(runs, 'link', link)
    # a row so that link() is reached
    (tmp_path / 'models' / 'a.safetensors').write_bytes(b'x' * 10)
    lib._index.upsert_file({'key': 'win:a', 'side': 'win', 'path': 'a', 'name': 'a', 'folder': '', 'root_id': 'models',
                            'root_label': 'm', 'rel': 'a', 'size': 1, 'mtime': 1.0, 'format': '', 'kind': '',
                            'base_model': '', 'meta': {}, 'tensors': 0, 'header_ok': True, 'error': '',
                            'is_link': False, 'real_path': 'a', 'sig': '', 'hf': None}, 1)
    ts = [threading.Thread(target=lib._relink) for _ in range(3)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert state['max'] == 1  # on the old code the three calculations overlap


# ---- B22: a hash error only marks the rows still at the size and mtime the attempt started from

def test_b22_a_late_hash_error_does_not_overwrite_a_changed_row(libs, tmp_path, make_st):
    f = tmp_path / 'models' / 'a.safetensors'
    make_st(f)
    lib = libs([root(tmp_path)])
    scan_and_wait(lib)
    k = key_of(f)
    old = lib._index.get(k)
    make_st(f, tensors={'w': ('F32', [4, 4])})  # the file changed: a rescan updates the row
    scan_and_wait(lib)
    new = lib._index.get(k)
    assert new['size'] != old['size']
    lib._index.set_hash_error(old['side'], old['real_path'], 'boom', old['size'], old['mtime'])
    assert lib._index.get(k)['hash_state'] != 'error'  # old code: 'error'
    lib._index.set_hash_error(new['side'], new['real_path'], 'boom', new['size'], new['mtime'])
    assert lib._index.get(k)['hash_state'] == 'error'
    lib._index.set_hash_error(new['side'], new['real_path'], 'again')  # without size and mtime: as before
    assert lib._index.get(k)['hash_error'] == 'again'


# ---- B14: run_samples checks links only for the newest candidates

def test_b14_run_samples_checks_only_the_newest_candidates(tmp_path, monkeypatch):
    job = tmp_path / 'job'
    (job / 'samples').mkdir(parents=True)
    (job / 'probes' / 'sub').mkdir(parents=True)
    base = time.time() - 5000
    for i in range(300):
        p = job / 'samples' / ('s%04d.png' % i)
        p.write_bytes(PNG)
        os.utime(p, (base + i, base + i))
    for i in range(20):
        p = job / 'probes' / 'sub' / ('p%03d.png' % i)
        p.write_bytes(PNG)
        os.utime(p, (base + 1000 + i, base + 1000 + i))
    calls = {'n': 0}
    real = os.path.realpath

    def counting(path, *a, **kw):
        calls['n'] += 1
        return real(path, *a, **kw)

    monkeypatch.setattr(previews.os.path, 'realpath', counting)
    out = previews.run_samples({'job_dir': str(job)}, 12)
    assert len(out) == 12
    assert [os.path.basename(x) for x in out[:3]] == ['p019.png', 'p018.png', 'p017.png']  # newest first
    assert calls['n'] < 60  # old code: a realpath pair for every one of the 320 pictures (> 640)


def test_b14_a_link_among_the_newest_is_skipped_and_the_next_one_is_used(tmp_path):
    job = tmp_path / 'job'
    (job / 'samples').mkdir(parents=True)
    outside = tmp_path / 'outside.png'
    outside.write_bytes(PNG)
    base = time.time() - 500
    for i in range(3):
        p = job / 'samples' / ('s%d.png' % i)
        p.write_bytes(PNG)
        os.utime(p, (base + i, base + i))
    link = job / 'samples' / 'newest.png'
    try:
        os.symlink(outside, link)
    except (OSError, NotImplementedError):
        pytest.skip('no symlinks here')
    out = previews.run_samples({'job_dir': str(job)}, 2)
    assert [os.path.basename(x) for x in out] == ['s2.png', 's1.png']


def test_b14_the_picture_list_of_one_open_is_made_once_and_never_for_another_file(libs, tmp_path, make_st, monkeypatch):
    out = tmp_path / 'trainer-out'
    job = out / 'job1'
    (out / '_history').mkdir(parents=True)
    (job / 'samples').mkdir(parents=True)
    (out / '_history' / 'run1.json').write_text(json.dumps(
        {'id': 'run1', 'job': 'job1', 'job_dir': str(job), 'started': 1.0}), encoding='utf-8')
    for i in range(3):
        (job / 'samples' / ('s%d.png' % i)).write_bytes(PNG)
        os.utime(job / 'samples' / ('s%d.png' % i), (time.time() - 100 + i, time.time() - 100 + i))
    make_st(job / 'lora.safetensors')
    make_st(job / 'other.safetensors', tensors={'w2': ('F32', [2, 2])})
    lib = libs([Root(id='trainer', label='trainer', side='win', path=str(out), kind='trainer')])
    scan_and_wait(lib)
    k = key_of(job / 'lora.safetensors')
    k2 = key_of(job / 'other.safetensors')
    calls = []
    real = lib._build_preview_entries
    monkeypatch.setattr(lib, '_build_preview_entries', lambda rec: (calls.append(rec['key']), real(rec))[1])
    lib.preview_list(k)
    for n in range(3):
        assert lib.preview_file(k, n) is not None
    assert calls == [k]  # one listing for the list and its pictures (old code: four)
    lib.preview_list(k2)
    assert calls == [k, k2]  # another file has its own list
    # a picture removed after the list was made is never served from the kept list: the list is made again
    path = lib.preview_file(k, 0)[0]
    monkeypatch.setattr(service, '_dir_stamp', lambda d: 0)  # as if the folder's change time had not moved
    lib.preview_list(k)  # (made again once, with the stamps as they are now)
    os.unlink(path)
    again = lib.preview_file(k, 0)
    assert again is None or again[0] != path
    # a picture that stopped being a picture (changed in place) is not served either
    nxt = lib.preview_file(k, 0)[0]
    with open(nxt, 'wb') as f:
        f.write(b'not a picture any more')
    again = lib.preview_file(k, 0)
    assert again is None or again[0] != nxt
    monkeypatch.undo()
    # a picture added shows up at once (the folder's change time is part of what the list is tied to)
    newp = job / 'samples' / 'new.png'
    newp.write_bytes(PNG)
    os.utime(newp, (time.time() + 50, time.time() + 50))
    assert len(lib.preview_list(k)) == 2  # s0 and the new one (s1 stopped being a picture, s2 was removed)
    assert os.path.basename(lib.preview_file(k, 0)[0]) == 'new.png'


# ---- B19: Civitai's older nsfw words

@pytest.mark.parametrize('word,level', [('None', 1), ('soft', 2), ('MATURE', 4), ('x', 8), (' Soft ', 2)])
def test_b19_nsfw_words_map_to_levels(word, level):
    url, value = civitai._preview([{'url': 'https://civitai.com/a.jpg', 'nsfw': word}])
    assert value == level  # old code: None
    assert civitai._preview([{'url': 'https://civitai.com/a.jpg', 'nsfwLevel': word}])[1] == level


def test_b19_unknown_or_missing_levels_are_blurred_and_known_ones_are_not():
    mature = Library._mature
    assert mature(None) is True and mature('Banana') is True and mature(8) is True and mature(4) is True
    assert mature(True) is True and mature(2) is True
    assert mature(1) is False and mature(False) is False
    answer = civitai.parse({'images': [{'url': 'https://civitai.com/a.jpg', 'nsfw': 'X'}]})
    assert mature(answer['preview_nsfw']) is True
    answer = civitai.parse({'images': [{'url': 'https://civitai.com/a.jpg', 'nsfw': 'None'}]})
    assert mature(answer['preview_nsfw']) is False


# ---- B24: the notes backup is not parsed on every status()

def test_b24_status_parses_the_backup_once(tmp_path, monkeypatch):
    s = notes.NotesStore(tmp_path)
    sha = 'a' * 64
    s.set(sha, note='one')
    s.set(sha, note='two')  # the second save writes the first one as the backup
    parsed = []
    real = notes._parse
    monkeypatch.setattr(notes, '_parse', lambda raw: (parsed.append(1), real(raw))[1])
    assert s.status()['backup_ok'] is True
    first = len(parsed)
    for _ in range(5):
        assert s.status()['backup_ok'] is True
    assert len(parsed) == first  # old code: one parse per call
    s.set(sha, note='three')  # a save rewrites the backup: it is looked at again
    assert s.status()['backup_ok'] is True and len(parsed) > first
    (tmp_path / 'notes.json.bak').write_bytes(b'junk')  # a backup damaged from outside is noticed
    assert s.status()['backup_ok'] is False
    os.unlink(tmp_path / 'notes.json.bak')
    assert s.status()['backup_ok'] is False


# ---- B27: Civitai answers are capped and redirects stay on civitai.com

class FakeResp:
    def __init__(self, body):
        self._b = io.BytesIO(body)

    def read(self, n=-1):
        return self._b.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_b27_an_answer_over_1_mib_is_refused(monkeypatch):
    big = b'{"x": "' + b'a' * (1024 * 1024 + 10) + b'"}'
    monkeypatch.setattr(civitai.urllib.request, 'urlopen', lambda req, timeout=None: FakeResp(big))
    with pytest.raises(civitai.CivitaiError, match='too large'):
        civitai.fetch('a' * 64)
    ok = json.dumps({'id': 1, 'modelId': 2, 'name': 'v'}).encode()
    monkeypatch.setattr(civitai.urllib.request, 'urlopen', lambda req, timeout=None: FakeResp(ok))
    assert civitai.fetch('a' * 64)['version'] == 'v'


def test_b27_a_redirect_to_another_host_is_refused():
    h = civitai._SameSiteRedirect()
    req = urllib.request.Request('https://civitai.com/api/v1/model-versions/by-hash/x')
    with pytest.raises(urllib.error.URLError):
        h.redirect_request(req, None, 302, 'Found', {}, 'https://evil.example.com/steal')
    with pytest.raises(urllib.error.URLError):
        h.redirect_request(req, None, 302, 'Found', {}, 'http://civitai.com/downgrade')
    nxt = h.redirect_request(req, None, 302, 'Found', {}, 'https://api.civitai.com/other')
    assert nxt is not None and nxt.full_url == 'https://api.civitai.com/other'


# ---- B28: WSL paths keep their case

def test_b28_wsl_paths_are_case_sensitive_and_windows_paths_are_not():
    assert runs._norm('wsl', '/home/A/x/') != runs._norm('wsl', '/home/a/x')
    assert runs._norm('wsl', '/home/A/x/') == '/home/A/x'
    assert runs._norm('win', 'C:\\Users\\A\\x') == runs._norm('win', 'c:/users/a/x')
    job = {'run_id': 'r', 'job': 'j', 'job_dir': '/home/A/out/job', 'started': 1.0, 'arch': '', 'trigger_word': ''}
    files = [{'key': 'a', 'side': 'wsl', 'path': '/home/A/out/job/l.safetensors', 'mtime': 5.0},
             {'key': 'b', 'side': 'wsl', 'path': '/home/a/out/job/l.safetensors', 'mtime': 5.0}]
    linked = runs.link(files, [job])
    assert linked['a'] is not None and linked['b'] is None
