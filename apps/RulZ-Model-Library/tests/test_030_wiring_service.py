"""0.3.0 wiring in the Library facade: trigger words (F4), previews (F5), notes/tags/favourites (F6) and the pickle
check (F8). Real Library on fake files in tmp_path; the network and the pickle scanner are stubbed where a test needs
that. The pickles here are only ever BUILT (bytes), never loaded."""
import csv
import io
import json
import os
import pickle
import sqlite3
import threading
import time

import pytest

from rulz_model_library import civitai, index, picklescan, previews, service, sources
from rulz_model_library.config import Root, Settings
from rulz_model_library.service import Library

PNG = b'\x89PNG\r\n\x1a\n' + b'\x00' * 40
JPG = b'\xff\xd8\xff\xe0' + b'\x00' * 40
GIF = b'GIF89a' + b'\x00' * 20


def wait_until(cond, timeout=20.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    raise AssertionError('timed out waiting')


def scan_and_wait(lib, root_ids=None):
    lib.rescan(root_ids)
    wait_until(lambda: not lib.scan_status()['running'])


def hash_and_wait(lib, keys=None):
    lib.start_hashing(keys)
    wait_until(lambda: not lib.hash_status()['running'])


@pytest.fixture(autouse=True)
def no_real_detection(monkeypatch):
    monkeypatch.setattr(sources, 'detect_roots', lambda s, wsl=True, cancel=None: [])
    monkeypatch.setattr(civitai, '_wait_turn', lambda: None)


@pytest.fixture
def libs(tmp_path):
    made = []

    def make(roots, data='data', **kw):
        lib = Library(Settings(roots=roots, hash_auto=kw.pop('hash_auto', False), **kw), data_dir=tmp_path / data)
        made.append(lib)
        return lib

    yield make
    for lib in made:
        lib.close()


def root(tmp_path, name='models', kind='custom'):
    folder = tmp_path / name
    folder.mkdir(exist_ok=True)
    return Root(id=name, label=name, side='win', path=str(folder), kind=kind)


def key_of(path):
    return 'win:' + str(path)


def hashed_lib(libs, tmp_path, make_st, names=('a.safetensors',), **kw):
    """A Library with one source holding the named files (all different content), scanned and hashed."""
    r = root(tmp_path)
    for i, n in enumerate(names):
        make_st(tmp_path / 'models' / n, tensors={'w%d' % i: ('F32', [2, 2])})
    lib = libs([r], **kw)
    scan_and_wait(lib)
    hash_and_wait(lib)
    return lib


# ===================================================================== F6 notes, tags, favourites

def test_notes_need_a_hash_and_are_not_stored_by_path(libs, tmp_path, make_st):
    r = root(tmp_path)
    make_st(tmp_path / 'models' / 'a.safetensors')
    lib = libs([r])
    scan_and_wait(lib)
    k = key_of(tmp_path / 'models' / 'a.safetensors')
    assert lib.file(k)['notes_ok'] is False
    with pytest.raises(ValueError, match='Hash this file first'):
        lib.set_notes(k, note='x')
    assert not (tmp_path / 'data' / 'notes.json').exists()  # nothing was written
    hash_and_wait(lib)
    assert lib.file(k)['notes_ok'] is True
    lib.set_notes(k, note='my note')
    assert (tmp_path / 'data' / 'notes.json').exists()


def test_notes_tags_and_favourite_show_on_the_record_and_survive_a_new_library(libs, tmp_path, make_st):
    lib = hashed_lib(libs, tmp_path, make_st)
    k = key_of(tmp_path / 'models' / 'a.safetensors')
    before = lib.view_version()
    entry = lib.set_notes(k, note='  good one  ', tags=['Anime', 'anime', 'style'], favourite=True)
    assert entry['note'] == 'good one' and entry['tags'] == ['Anime', 'style'] and entry['favourite'] is True
    assert lib.view_version() != before  # the page redraws on it
    rec = lib.file(k)
    assert (rec['note'], rec['tags'], rec['favourite']) == ('good one', ['Anime', 'style'], True)
    assert lib.all_tags() == ['Anime', 'style']
    lib.close()
    again = libs([root(tmp_path)], data='data')  # the same data folder, a fresh start
    scan_and_wait(again)
    rec = again.file(k)
    assert rec['note'] == 'good one' and rec['favourite'] is True  # keyed by SHA-256, read from notes.json


def test_an_index_rebuild_does_not_lose_notes(libs, tmp_path, make_st):
    lib = hashed_lib(libs, tmp_path, make_st)
    k = key_of(tmp_path / 'models' / 'a.safetensors')
    lib.set_notes(k, note='keep me', favourite=True)
    lib.close()
    (tmp_path / 'data' / 'index.sqlite').unlink()  # the index is gone: a new one is made
    again = libs([root(tmp_path)], data='data')
    scan_and_wait(again)
    hash_and_wait(again)
    assert again.file(k)['note'] == 'keep me' and again.file(k)['favourite'] is True


def test_identical_copies_share_one_entry_and_a_rename_keeps_it(libs, tmp_path, make_st):
    r = root(tmp_path)
    make_st(tmp_path / 'models' / 'a.safetensors')
    (tmp_path / 'models' / 'b.safetensors').write_bytes((tmp_path / 'models' / 'a.safetensors').read_bytes())
    lib = libs([r])
    scan_and_wait(lib)
    hash_and_wait(lib)
    ka, kb = key_of(tmp_path / 'models' / 'a.safetensors'), key_of(tmp_path / 'models' / 'b.safetensors')
    lib.set_notes(ka, tags=['shared'])
    assert lib.file(kb)['tags'] == ['shared']  # the same content
    wait_until(lambda: not lib.action_status()['running'])
    lib.rename(ka, 'renamed.safetensors')
    wait_until(lambda: lib.action_status()['last'] is not None and not lib.action_status()['running'])
    new = key_of(tmp_path / 'models' / 'renamed.safetensors')
    assert lib.file(new)['tags'] == ['shared']  # follows the rename
    assert len(lib._notes.items()) == 1


def test_a_changed_file_has_no_notes_until_it_is_hashed_again(libs, tmp_path, make_st):
    lib = hashed_lib(libs, tmp_path, make_st)
    p = tmp_path / 'models' / 'a.safetensors'
    k = key_of(p)
    lib.set_notes(k, note='old content')
    make_st(p, tensors={'other': ('F32', [4, 4])})
    os.utime(p, (time.time() + 50, time.time() + 50))
    scan_and_wait(lib)
    rec = lib.file(k)
    assert rec['hash_state'] == 'stale' and rec['notes_ok'] is False and rec['note'] == ''
    with pytest.raises(ValueError, match='Hash this file first'):
        lib.set_notes(k, note='new')


def test_files_filters_favourites_and_tags_and_the_search_reads_notes(libs, tmp_path, make_st):
    lib = hashed_lib(libs, tmp_path, make_st, names=('a.safetensors', 'b.safetensors', 'c.safetensors'))
    ka, kb, kc = (key_of(tmp_path / 'models' / n) for n in ('a.safetensors', 'b.safetensors', 'c.safetensors'))
    lib.set_notes(ka, favourite=True, tags=['portrait'], note='works great with zebra prompts')
    lib.set_notes(kb, tags=['Portrait', 'bad'])
    names = lambda recs: sorted(r['name'] for r in recs)  # noqa: E731
    assert names(lib.files(favourites_only=True)) == ['a.safetensors']
    assert names(lib.files(tag='portrait')) == ['a.safetensors', 'b.safetensors']  # case does not matter
    assert names(lib.files(tag='bad')) == ['b.safetensors']
    assert names(lib.files(tag='bad', favourites_only=True)) == []
    assert names(lib.files(search='zebra')) == ['a.safetensors']  # the note
    assert names(lib.files(search='bad')) == ['b.safetensors']  # a tag
    assert names(lib.files(search='portrait zebra')) == ['a.safetensors']
    assert len(lib.files()) == 3
    f = lib.facets()
    assert f['favourites'] == 1 and f['tags'] == {'portrait': 2, 'bad': 1}
    out = Library.records_csv(lib.files(tag='portrait'))
    rows = list(csv.reader(io.StringIO(out[3:].decode('utf-8'), newline='')))
    assert rows[0][-5:] == ['favourite', 'tags', 'note', 'used_by', 'update_version']
    assert rows[1][-5:-2] == ['yes', 'portrait', 'works great with zebra prompts']
    assert rows[2][-5:-2] == ['', 'bad; Portrait', '']
    assert list(csv.reader(io.StringIO(lib.export_csv(favourites_only=True)[3:].decode('utf-8'), newline='')))[1][0] \
        == 'a.safetensors'


def test_a_note_that_starts_like_a_formula_is_made_safe_in_the_csv(libs, tmp_path, make_st):
    lib = hashed_lib(libs, tmp_path, make_st)
    lib.set_notes(key_of(tmp_path / 'models' / 'a.safetensors'), note='=HYPERLINK("x")')
    rows = list(csv.reader(io.StringIO(lib.export_csv()[3:].decode('utf-8'), newline='')))
    assert rows[1][-3] == "'=HYPERLINK(\"x\")"


def test_bad_values_are_refused_with_a_sentence(libs, tmp_path, make_st):
    lib = hashed_lib(libs, tmp_path, make_st)
    k = key_of(tmp_path / 'models' / 'a.safetensors')
    with pytest.raises(ValueError, match='at most'):
        lib.set_notes(k, note='x' * 5000)
    with pytest.raises(ValueError, match='not in the library'):
        lib.set_notes('win:C:\\nowhere.safetensors', note='x')
    assert lib.file(k)['note'] == ''


def test_a_damaged_notes_file_is_read_only_shown_as_a_notice_and_never_overwritten(tmp_path, make_st, monkeypatch):
    data = tmp_path / 'data'
    data.mkdir()
    (data / 'notes.json').write_text('{ this is not json', encoding='utf-8')
    make_st(tmp_path / 'models' / 'a.safetensors')
    lib = Library(Settings(roots=[root(tmp_path)], hash_auto=False), data_dir=data)
    try:
        scan_and_wait(lib)
        hash_and_wait(lib)
        (n,) = [x for x in lib.notices() if x['id'] == 'notes-problem']
        assert n['state'] == 'damaged' and n['backup_ok'] is False and 'damaged' in n['detail']
        with pytest.raises(ValueError, match='read-only'):
            lib.set_notes(key_of(tmp_path / 'models' / 'a.safetensors'), note='x')
        assert (data / 'notes.json').read_text(encoding='utf-8') == '{ this is not json'  # untouched
        lib.dismiss_notice('notes-problem')
        assert not [x for x in lib.notices() if x['id'] == 'notes-problem']
        assert lib.files()  # the library itself works
    finally:
        lib.close()


def test_the_backup_can_be_put_back(tmp_path, make_st):
    data = tmp_path / 'data'
    data.mkdir()
    good = {'version': 1, 'items': {'ab' * 32: {'note': 'saved', 'tags': ['t'], 'favourite': True,
                                                 'updated_at': 5.0}}}
    (data / 'notes.json').write_text('garbage', encoding='utf-8')
    (data / 'notes.json.bak').write_text(json.dumps(good), encoding='utf-8')
    lib = Library(Settings(roots=[], hash_auto=False), data_dir=data)
    try:
        (n,) = [x for x in lib.notices() if x['id'] == 'notes-problem']
        assert n['backup_ok'] is True
        lib.restore_notes_backup()
        assert not [x for x in lib.notices() if x['id'] == 'notes-problem']
        assert lib.notes_status()['state'] == 'ok' and lib.all_tags() == ['t']
        assert any(p.name.startswith('notes.json.broken-') for p in data.iterdir())  # the damaged file is kept
    finally:
        lib.close()


def test_with_a_settings_problem_nothing_is_written_to_the_notes(tmp_path, make_st):
    data = tmp_path / 'data'
    data.mkdir()
    (data / 'settings.json').write_text('{ not json', encoding='utf-8')
    lib = Library(data_dir=data)
    try:
        assert lib.settings_status()['problem']
        with pytest.raises(ValueError, match='settings file'):
            lib.set_notes('win:C:\\x.safetensors', note='x')
        with pytest.raises(ValueError, match='settings file'):
            lib.remove_downloaded_previews()
        assert lib.preview_list('win:C:\\x.safetensors') == []
        assert not (data / 'notes.json').exists()
    finally:
        lib.close()


# ===================================================================== F5 previews

def test_the_first_local_picture_is_the_main_one_and_is_served_by_key(libs, tmp_path, make_st):
    r = root(tmp_path)
    make_st(tmp_path / 'models' / 'a.safetensors')
    (tmp_path / 'models' / 'a.png').write_bytes(PNG)
    (tmp_path / 'models' / 'a.preview.png').write_bytes(JPG)  # the .preview name comes first (a JPEG inside)
    lib = libs([r])
    scan_and_wait(lib)
    k = key_of(tmp_path / 'models' / 'a.safetensors')
    pics = lib.preview_list(k)
    assert [(p['n'], p['source'], p['mature']) for p in pics] == [(0, 'local', False)]
    path, media = lib.preview_file(k, 0)
    assert os.path.basename(path) == 'a.preview.png' and media == 'image/jpeg'  # the bytes decide, not the name
    assert 'path' not in pics[0]


def test_only_real_pictures_under_20_mib_are_served(libs, tmp_path, make_st, monkeypatch):
    r = root(tmp_path)
    make_st(tmp_path / 'models' / 'a.safetensors')
    (tmp_path / 'models' / 'a.png').write_text('not a picture, only named like one')
    lib = libs([r])
    scan_and_wait(lib)
    k = key_of(tmp_path / 'models' / 'a.safetensors')
    assert lib.preview_list(k) == [] and lib.preview_file(k, 0) is None
    (tmp_path / 'models' / 'a.png').write_bytes(PNG)
    assert lib.preview_file(k, 0) is not None
    monkeypatch.setattr(previews, 'MAX_SERVE', 10)  # "over 20 MiB" without a 20 MiB file
    assert lib.preview_file(k, 0) is None and lib.preview_list(k) == []


def test_a_key_or_number_the_library_did_not_list_serves_nothing(libs, tmp_path, make_st):
    r = root(tmp_path)
    make_st(tmp_path / 'models' / 'a.safetensors')
    (tmp_path / 'models' / 'a.png').write_bytes(PNG)
    secret = tmp_path / 'secret.png'
    secret.write_bytes(PNG)
    lib = libs([r])
    scan_and_wait(lib)
    k = key_of(tmp_path / 'models' / 'a.safetensors')
    assert lib.preview_file(k, 1) is None and lib.preview_file(k, -1) is None
    assert lib.preview_file(k, True) is None and lib.preview_file(k, '0') is None
    for bad in ('', 'win:' + str(secret), '../secret.png', str(secret), 'win:' + str(tmp_path / 'models' / '..' /
                                                                               'secret.png')):
        assert lib.preview_file(bad, 0) is None, bad  # a key the index does not hold: not a path to open


def make_trainer(tmp_path, samples=3, probes=0):
    """A Trainer output folder with one run whose job folder holds a LoRA, sample pictures and probe pictures."""
    out = tmp_path / 'trainer-out'
    job = out / 'job1'
    (out / '_history').mkdir(parents=True)
    (job / 'samples').mkdir(parents=True)
    (job / 'probes').mkdir(parents=True)
    (out / '_history' / 'run1.json').write_text(json.dumps(
        {'id': 'run1', 'job': 'job1', 'job_dir': str(job), 'started': 1.0,
         'config_all': {'trigger_word': 'zqx'}}), encoding='utf-8')
    base = time.time() - 1000
    for i in range(samples):
        p = job / 'samples' / ('s%02d.png' % i)
        p.write_bytes(PNG)
        os.utime(p, (base + i * 10, base + i * 10))
    for i in range(probes):
        p = job / 'probes' / ('p%02d.png' % i)
        p.write_bytes(PNG)
        os.utime(p, (base + 500 + i, base + 500 + i))
    return out, job


def test_a_linked_run_gives_its_newest_sample_and_the_others_as_thumbnails(libs, tmp_path, make_st):
    out, job = make_trainer(tmp_path, samples=4)
    make_st(job / 'lora.safetensors')
    lib = libs([Root(id='trainer', label='trainer', side='win', path=str(out), kind='trainer')])
    scan_and_wait(lib)
    k = key_of(job / 'lora.safetensors')
    assert lib.file(k)['run']['run_id'] == 'run1'
    pics = lib.preview_list(k)
    assert [p['source'] for p in pics] == ['run'] * 4
    main = lib.preview_file(k, 0)[0]
    assert os.path.basename(main) == 's03.png'  # the newest first
    assert [os.path.basename(lib.preview_file(k, i)[0]) for i in (1, 2, 3)] == ['s02.png', 's01.png', 's00.png']


def test_at_most_twelve_run_thumbnails_and_a_local_picture_beats_the_run(libs, tmp_path, make_st):
    out, job = make_trainer(tmp_path, samples=10, probes=6)
    make_st(job / 'lora.safetensors')
    lib = libs([Root(id='trainer', label='trainer', side='win', path=str(out), kind='trainer')])
    scan_and_wait(lib)
    k = key_of(job / 'lora.safetensors')
    pics = lib.preview_list(k)
    assert len(pics) == 12  # 1 main + 11 others: never more than 12 run pictures in all
    (job / 'lora.png').write_bytes(GIF)
    pics = lib.preview_list(k)
    assert pics[0]['source'] == 'local' and len(pics) == 13  # the local one, then the run's 12
    assert [p['source'] for p in pics[1:]] == ['run'] * 12


def test_a_run_whose_record_is_gone_has_no_run_pictures(libs, tmp_path, make_st):
    out, job = make_trainer(tmp_path)
    make_st(job / 'lora.safetensors')
    lib = libs([Root(id='trainer', label='trainer', side='win', path=str(out), kind='trainer')])
    scan_and_wait(lib)
    (out / '_history' / 'run1.json').unlink()
    lib._runs_cache = (0.0, {})
    assert lib.preview_list(key_of(job / 'lora.safetensors')) == []


def fake_lookup(monkeypatch, url='https://civitai.com/api/image.jpeg', nsfw=1, words=('zqx',)):
    """civitai.fetch answers like parse() would, without any network."""
    answer = {'model': 'Style', 'version': 'v1', 'base_model': 'SDXL', 'url': 'https://civitai.com/models/1',
              'type': 'LORA', 'trained_words': list(words), 'preview_url': url, 'preview_nsfw': nsfw,
              'checked_at': time.time()}
    calls = []

    def fetch(sha):
        calls.append(sha)
        return dict(answer)

    monkeypatch.setattr(civitai, 'fetch', fetch)
    return calls


def fake_download(monkeypatch, fail=None):
    """previews.download_civitai_preview writes a PNG into the cache like the real one, without any network."""
    got = []

    def download(url, folder, sha, opener=None, guard=None):
        got.append((url, sha))
        if fail:
            raise previews.PreviewError(fail)
        target = previews.civitai_preview_path(folder, sha)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(PNG)
        return target

    monkeypatch.setattr(previews, 'download_civitai_preview', download)
    return got


def test_civitai_previews_are_off_by_default_and_nothing_is_downloaded(libs, tmp_path, make_st, monkeypatch):
    lib = hashed_lib(libs, tmp_path, make_st)
    assert lib.settings().civitai_previews is False
    calls, got = fake_lookup(monkeypatch), fake_download(monkeypatch)
    k = key_of(tmp_path / 'models' / 'a.safetensors')
    rec = lib.civitai_lookup(k)
    assert calls and rec['civitai']['preview_url']  # the answer carries the address ...
    time.sleep(0.3)
    assert got == []  # ... but the switch is off: no download
    assert not (tmp_path / 'data' / 'previews').exists()
    assert lib.preview_list(k) == [] and lib.preview_hint(k)['enabled'] is False
    with pytest.raises(ValueError, match='Turn on'):
        lib.request_preview(k)


def test_with_the_switch_on_a_lookup_downloads_the_picture_off_the_callers_thread(libs, tmp_path, make_st,
                                                                                   monkeypatch):
    lib = hashed_lib(libs, tmp_path, make_st, civitai_previews=True)
    fake_lookup(monkeypatch, nsfw=1)
    got = fake_download(monkeypatch)
    seen = []
    real = threading.Thread

    def spy(*a, **kw):
        if kw.get('name') == 'ml-previews':
            seen.append(kw['target'])
        return real(*a, **kw)

    monkeypatch.setattr(service.threading, 'Thread', spy)
    k = key_of(tmp_path / 'models' / 'a.safetensors')
    before = lib.view_version()
    lib.civitai_lookup(k)
    wait_until(lambda: lib.preview_list(k) != [])
    assert len(got) == 1 and got[0][0] == 'https://civitai.com/api/image.jpeg' and got[0][1] == lib.file(k)['sha256']
    assert seen  # a worker thread did it
    (pic,) = lib.preview_list(k)
    assert pic['source'] == 'civitai' and pic['mature'] is False
    assert lib.view_version() != before  # the page redraws when the picture arrives
    assert len(list((tmp_path / 'data' / 'previews').glob(lib.file(k)['sha256'] + '.*'))) == 1
    assert not list((tmp_path / 'models').glob('*.png'))  # never next to the models
    assert lib.preview_hint(k)['cached'] is True
    assert lib.preview_file(k, 0)[1] == 'image/png'


def test_downloads_are_paced_like_the_lookups(libs, tmp_path, make_st, monkeypatch):
    lib = hashed_lib(libs, tmp_path, make_st, names=('a.safetensors', 'b.safetensors'), civitai_previews=True)
    fake_lookup(monkeypatch)
    got = fake_download(monkeypatch)
    turns = []
    monkeypatch.setattr(civitai, '_wait_turn', lambda: turns.append(1))
    lib.civitai_lookup_all()
    wait_until(lambda: len(got) == 2)
    wait_until(lambda: not lib.civitai_status()['running'])
    assert len(turns) == 2  # one wait before each download (the lookups are stubbed)


def test_turning_the_switch_off_stops_further_downloads(libs, tmp_path, make_st, monkeypatch):
    lib = hashed_lib(libs, tmp_path, make_st, names=('a.safetensors', 'b.safetensors', 'c.safetensors'),
                     civitai_previews=True)
    fake_lookup(monkeypatch)
    got = fake_download(monkeypatch)
    gate = threading.Event()
    monkeypatch.setattr(civitai, '_wait_turn', lambda: gate.wait(5))
    for r in lib.files():
        lib._queue_preview(r['sha256'], 'https://civitai.com/x.jpeg')
    assert len(lib._pv_queue) == 3
    lib.update_settings(civitai_previews=False)
    gate.set()
    wait_until(lambda: lib._pv_thread is None)
    assert got == [] and lib._pv_queue == {}


def test_a_failed_download_is_a_short_message_and_never_loops(libs, tmp_path, make_st, monkeypatch):
    lib = hashed_lib(libs, tmp_path, make_st, civitai_previews=True)
    fake_lookup(monkeypatch)
    got = fake_download(monkeypatch, fail='Civitai answered 500 for the picture.')
    k = key_of(tmp_path / 'models' / 'a.safetensors')
    lib.civitai_lookup(k)
    wait_until(lambda: lib.preview_hint(k)['error'] != '')
    time.sleep(0.2)
    assert len(got) == 1 and 'answered 500' in lib.preview_hint(k)['error']
    assert lib.preview_list(k) == [] and lib.preview_hint(k)['can_download'] is True  # it can be asked again


def test_an_answer_from_before_0_3_0_offers_a_new_lookup_and_does_not_refetch_alone(libs, tmp_path, make_st,
                                                                                    monkeypatch):
    lib = hashed_lib(libs, tmp_path, make_st, civitai_previews=True)
    calls = fake_lookup(monkeypatch)
    got = fake_download(monkeypatch)
    k = key_of(tmp_path / 'models' / 'a.safetensors')
    sha = lib.file(k)['sha256']
    lib._index.put_civitai(sha, {'model': 'Old', 'version': 'v1', 'base_model': '', 'url': '', 'type': 'LORA',
                                 'trained_words': [], 'checked_at': time.time()})  # no preview_url key at all
    assert lib.preview_hint(k)['lookup_again'] is True
    lib.civitai_lookup_all()  # fresh in the cache: not asked again, and no picture address to download
    wait_until(lambda: not lib.civitai_status()['running'])
    assert calls == [] and got == []
    lib.civitai_lookup(k)  # the single lookup asks again and gets one
    wait_until(lambda: lib.preview_list(k) != [])
    assert len(calls) == 1 and lib.preview_hint(k)['lookup_again'] is False


def test_a_known_address_is_downloaded_when_asked_for(libs, tmp_path, make_st, monkeypatch):
    lib = hashed_lib(libs, tmp_path, make_st)
    fake_lookup(monkeypatch)
    got = fake_download(monkeypatch)
    k = key_of(tmp_path / 'models' / 'a.safetensors')
    lib.civitai_lookup(k)  # switch off: only the address is stored
    lib.update_settings(civitai_previews=True)
    assert lib.preview_hint(k)['can_download'] is True
    lib.request_preview(k)
    wait_until(lambda: lib.preview_list(k) != [])
    assert len(got) == 1 and lib.preview_hint(k)['can_download'] is False


def test_a_mature_picture_is_marked_and_the_level_rules(libs, tmp_path, make_st, monkeypatch):
    assert [Library._mature(v) for v in (None, False, True, 0, 1, 2, 4, 16, 'x')] == \
        [True, False, True, False, False, True, True, True, True]  # unknown level: blurred (audit B19)
    lib = hashed_lib(libs, tmp_path, make_st, civitai_previews=True)
    fake_lookup(monkeypatch, nsfw=4)
    fake_download(monkeypatch)
    k = key_of(tmp_path / 'models' / 'a.safetensors')
    lib.civitai_lookup(k)
    wait_until(lambda: lib.preview_list(k) != [])
    assert lib.preview_list(k)[0]['mature'] is True


def test_downloaded_pictures_stay_when_the_switch_goes_off_and_remove_deletes_only_cache_files(libs, tmp_path,
                                                                                                  make_st, monkeypatch):
    lib = hashed_lib(libs, tmp_path, make_st, civitai_previews=True)
    fake_lookup(monkeypatch)
    fake_download(monkeypatch)
    k = key_of(tmp_path / 'models' / 'a.safetensors')
    lib.civitai_lookup(k)
    wait_until(lambda: lib.preview_list(k) != [])
    lib.update_settings(civitai_previews=False)
    assert lib.preview_list(k) != []  # already downloaded: stays
    cache = tmp_path / 'data' / 'previews'
    (cache / 'readme.txt').write_text('mine')
    (cache / ('f' * 64 + '.png.part')).write_text('x')
    (cache / 'sub').mkdir()
    (cache / 'sub' / ('e' * 64 + '.png')).write_bytes(PNG)
    outside = tmp_path / 'models' / ('d' * 64 + '.png')
    outside.write_bytes(PNG)
    assert lib.preview_cache_info() == {'count': 1, 'bytes': len(PNG)}
    res = lib.remove_downloaded_previews()
    assert res == {'removed': 1, 'bytes': len(PNG), 'failed': 0}
    assert lib.preview_list(k) == []
    assert (cache / 'readme.txt').exists() and (cache / 'sub' / ('e' * 64 + '.png')).exists() and outside.exists()
    assert lib.preview_cache_info() == {'count': 0, 'bytes': 0}


def test_a_picture_that_cannot_be_listed_never_breaks_the_record_or_the_page(libs, tmp_path, make_st, monkeypatch):
    r = root(tmp_path)
    make_st(tmp_path / 'models' / 'a.safetensors')
    lib = libs([r])
    scan_and_wait(lib)
    monkeypatch.setattr(previews, 'local_candidates', lambda p: (_ for _ in ()).throw(RuntimeError('boom')))
    k = key_of(tmp_path / 'models' / 'a.safetensors')
    assert lib.preview_list(k) == [] and lib.preview_file(k, 0) is None
    assert lib.file(k) is not None


# ===================================================================== F4 trigger words

def test_the_record_carries_the_civitai_type_and_trigger_words(libs, tmp_path, make_st, monkeypatch):
    lib = hashed_lib(libs, tmp_path, make_st)
    fake_lookup(monkeypatch, words=('zqx', 'in the style of zqx'))
    k = key_of(tmp_path / 'models' / 'a.safetensors')
    civ = lib.civitai_lookup(k)['civitai']
    assert civ['type'] == 'LORA' and civ['trained_words'] == ['zqx', 'in the style of zqx']


# ===================================================================== F8 the pickle check

class Evil:
    def __reduce__(self):
        return os.system, ('echo never run',)


def evil_bytes():
    return pickle.dumps(Evil(), protocol=2)  # built, never loaded


def tensor_state() -> bytes:
    return (b'\x80\x02ccollections\nOrderedDict\n)Rq\x00X\x01\x00\x00\x00wq\x01'
            b'ctorch._utils\n_rebuild_tensor_v2\nq\x02)Rq\x03ctorch\nFloatStorage\nq\x04\x85Rq\x05s.')


def unusual_bytes():
    return b'\x80\x02cmypackage.models\nNet\n)Rq\x00.'


def pk_state(lib, k):
    return (lib.file(k)['pickle'] or {}).get('state')


def make_pickles(tmp_path):
    m = tmp_path / 'models'
    m.mkdir(exist_ok=True)
    pad = b'\x00' * (1024 * 1024 + 16)  # files under 1 MiB are taken for configs and not listed
    (m / 'evil.pt').write_bytes(evil_bytes() + pad)
    (m / 'fine.ckpt').write_bytes(tensor_state() + pad)
    (m / 'odd.pth').write_bytes(unusual_bytes() + pad)
    (m / 'plain.bin').write_bytes(pad)  # a .bin that holds no pickle
    return {n: key_of(m / n) for n in ('evil.pt', 'fine.ckpt', 'odd.pth', 'plain.bin')}


def test_pickle_files_are_checked_in_the_background_and_a_dangerous_one_is_a_problem(libs, tmp_path, make_st):
    keys = make_pickles(tmp_path)
    make_st(tmp_path / 'models' / 'safe.safetensors')
    lib = libs([root(tmp_path)])
    scan_and_wait(lib)
    wait_until(lambda: all(pk_state(lib, k) == 'checked' for k in keys.values()))
    ev, fine, odd, plain = (lib.file(keys[n])['pickle'] for n in ('evil.pt', 'fine.ckpt', 'odd.pth', 'plain.bin'))
    assert ev['verdict'] == 'danger' and 'os.system' in ev['dangerous'] + ev['unknown'] or 'posix.system' in \
        ev['dangerous'] or 'nt.system' in ev['dangerous']
    assert fine['verdict'] == 'ok' and odd['verdict'] == 'warn' and 'mypackage.models.Net' in odd['unknown']
    assert plain['format'] == 'not-pickle' and plain['verdict'] == 'ok'
    assert lib.file(keys['evil.pt'])['flags'] == ['unsafe pickle']
    assert lib.file(keys['fine.ckpt'])['flags'] == [] and lib.file(keys['odd.pth'])['flags'] == []
    assert [p['name'] for p in lib.problems()] == ['evil.pt']  # the Problems tab lists the dangerous one
    assert lib.facets()['flags'] == {'unsafe pickle': 1}
    assert lib.file(key_of(tmp_path / 'models' / 'safe.safetensors'))['pickle'] is None  # not a pickle name


def test_a_cached_result_is_used_until_the_file_changes(libs, tmp_path, monkeypatch):
    keys = make_pickles(tmp_path)
    calls = []
    real = picklescan.scan
    monkeypatch.setattr(picklescan, 'scan', lambda p: (calls.append(os.path.basename(p)), real(p))[1])
    lib = libs([root(tmp_path)])
    scan_and_wait(lib)
    wait_until(lambda: all(pk_state(lib, k) == 'checked' for k in keys.values()))
    first = len(calls)
    assert first == 4
    scan_and_wait(lib)  # nothing changed: nothing is read again
    lib._start_pickle_check()
    time.sleep(0.5)
    assert len(calls) == first
    lib.close()
    again = libs([root(tmp_path)], data='data')  # the cache is in the index: a restart reads nothing either
    scan_and_wait(again)
    time.sleep(0.5)
    assert len(calls) == first and pk_state(again, keys['evil.pt']) == 'checked'
    p = tmp_path / 'models' / 'fine.ckpt'
    p.write_bytes(unusual_bytes() + b'\x00' * (1024 * 1024 + 16))  # a changed file is checked again
    os.utime(p, (time.time() + 99, time.time() + 99))
    scan_and_wait(again)
    wait_until(lambda: (again.file(keys['fine.ckpt'])['pickle'] or {}).get('verdict') == 'warn')
    assert calls.count('fine.ckpt') == 2


def test_a_file_that_cannot_be_read_is_not_checked_and_tried_again_only_at_the_next_scan(libs, tmp_path, monkeypatch):
    keys = make_pickles(tmp_path)
    calls = []

    def scan(path):
        calls.append(os.path.basename(path))
        res = {'format': 'unreadable', 'expected': [], 'dangerous': [], 'unknown': [], 'unresolved': 0, 'reduce': 0,
               'build': 0, 'error': 'The file could not be read (denied).', 'checked_bytes': 0}
        return res

    monkeypatch.setattr(picklescan, 'scan', scan)
    lib = libs([root(tmp_path)])
    scan_and_wait(lib)
    wait_until(lambda: all(pk_state(lib, k) == 'not-checked' for k in keys.values()))
    assert len(calls) == 4  # once each, no loop
    pk = lib.file(keys['evil.pt'])['pickle']
    assert pk['verdict'] == '' and 'denied' in pk['error'] and lib.file(keys['evil.pt'])['flags'] == []
    lib._start_pickle_check()
    time.sleep(0.4)
    assert len(calls) == 4  # no scan, no retry
    scan_and_wait(lib)  # the next scan resets them
    wait_until(lambda: len(calls) == 8)
    assert pk_state(lib, keys['evil.pt']) == 'not-checked'


def test_the_check_waits_for_scans_hashing_and_file_actions(libs, tmp_path):
    make_pickles(tmp_path)
    lib = libs([root(tmp_path)])
    scan_and_wait(lib)
    wait_until(lambda: lib._pickle_thread is None)
    assert lib._pickle_turn() is True and not lib._pickle_idle.is_set()
    lib._pickle_idle.set()
    lib._act['running'] = True
    assert lib._pickle_turn() is False and lib._pickle_idle.is_set()  # a file action: never
    lib._act['running'] = False
    lib._scan['running'] = True
    assert lib._pickle_turn() is False
    lib._scan['running'] = False
    lib._hash._pending['x'] = 1  # something queued for hashing
    assert lib._pickle_turn() is False
    lib._hash._pending.clear()
    assert lib._pickle_turn() is True
    lib._pickle_idle.set()


def test_a_file_action_waits_for_a_file_the_check_has_open(libs, tmp_path, monkeypatch):
    keys = make_pickles(tmp_path)
    started, release = threading.Event(), threading.Event()
    real = picklescan.scan

    def slow(path):
        started.set()
        release.wait(10)
        return real(path)

    monkeypatch.setattr(picklescan, 'scan', slow)
    lib = libs([root(tmp_path)])
    lib.rescan()
    assert started.wait(10)  # the check holds a file now
    wait_until(lambda: not lib.scan_status()['running'])
    assert not lib._pickle_idle.is_set()
    lib.rename(keys['fine.ckpt'], 'renamed.ckpt')
    time.sleep(0.4)
    assert lib.action_status()['running']  # waiting for the check to let go
    assert (tmp_path / 'models' / 'fine.ckpt').exists()
    release.set()
    wait_until(lambda: not lib.action_status()['running'])
    assert lib.action_status()['last']['ok'] is True and (tmp_path / 'models' / 'renamed.ckpt').exists()


def test_closing_ends_the_check(libs, tmp_path, monkeypatch):
    make_pickles(tmp_path)
    lib = libs([root(tmp_path)])
    scan_and_wait(lib)
    wait_until(lambda: lib._pickle_thread is None)
    lib.close()
    assert lib._pickle_thread is None


# ---- the index keeps working for an index made before 0.3.0

def test_an_index_from_before_0_3_0_gets_the_new_table_and_keeps_its_rows(tmp_path):
    path = tmp_path / 'old.sqlite'
    old_schema = index.SCHEMA.replace(
        'CREATE TABLE IF NOT EXISTS pickle_scans (key TEXT PRIMARY KEY, size INTEGER, mtime REAL, verdict TEXT, '
        'json TEXT,\n    checked_at REAL);\n', '')
    assert 'pickle_scans' not in old_schema
    conn = sqlite3.connect(path)
    conn.executescript(old_schema)
    conn.execute("INSERT INTO files(key, side, path, name, size, mtime, header_ok) VALUES "
                 "('win:C:\\\\m\\\\a.pt', 'win', 'C:\\\\m\\\\a.pt', 'a.pt', 10, 1.0, 1)")
    conn.execute("INSERT INTO meta(k, v) VALUES ('wsl_distro', 'Ubuntu')")
    conn.commit()
    conn.close()
    idx = index.Index(path)
    try:
        assert idx.rebuilt is None and idx.get_meta('wsl_distro') == 'Ubuntu' and idx.count() == 1
        assert idx.pickle_map() == {}
        idx.put_pickle('win:C:\\m\\a.pt', 10, 1.0, 'ok', {'format': 'pickle'})
        assert idx.pickle_map()['win:C:\\m\\a.pt']['verdict'] == 'ok'
        assert idx.prune_pickle() == 1  # no such file row: dropped
        assert idx.pickle_map() == {}
    finally:
        idx.close()


def test_a_pickle_check_thread_that_could_not_start_does_not_break_close(libs, tmp_path, monkeypatch):
    """Seen once in a full Windows run: Thread.start() failed for ml-pickle, and close() then raised
    'cannot join thread before it is started'."""
    lib = libs([root(tmp_path)])
    real_start = threading.Thread.start

    def failing_start(self):
        if self.name == 'ml-pickle':
            raise RuntimeError("can't start new thread")
        return real_start(self)

    monkeypatch.setattr(threading.Thread, 'start', failing_start)
    lib._start_pickle_check()  # logged, not raised
    assert lib._pickle_thread is None
    monkeypatch.setattr(threading.Thread, 'start', real_start)
    lib.close()  # no RuntimeError
