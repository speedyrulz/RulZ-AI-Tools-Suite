"""1.22.0, search a whole repo or bucket: the matcher, the scan with its limits, and what download, send, kits and
delete do with files of several folders. No NiceGUI, no network."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mem_hub import MemHub  # noqa: E402

from rulz_hf_manager import config, hub, kits, search, transfers, unfinished, vast  # noqa: E402
from rulz_hf_manager.jobs import Job  # noqa: E402

FILES = {
    'README.md': b'readme', 'a/krea.safetensors': b'one', 'a/deep/er/Krea_V2.safetensors': b'two',
    'b/krea.safetensors': b'three', 'b/notes.txt': b'four', 'loras/x.txt': b'five',
}


@pytest.fixture
def mem(monkeypatch, tmp_path):
    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))  # the zips

    def make(files=FILES, **kw) -> MemHub:
        made = MemHub(files, **kw)
        monkeypatch.setattr(hub, '_fixed_api', made)
        return made
    return make


def fs_of(kind='model') -> hub.RemoteFS:
    return hub.open_fs(kind, 'u/r')


def searched(query, folder='', hidden=True, kind='model') -> search.Search:
    s = search.Search(fs_of(kind), query, folder, hidden)
    s.run()
    return s


def paths(entries) -> list[str]:
    return sorted(e.path for e in entries)


# ---------------------------------------------------------------- what matches

@pytest.mark.parametrize(('query', 'folder', 'hits'), [
    ('KREA', '', {'a/krea.safetensors', 'a/deep/er/Krea_V2.safetensors', 'b/krea.safetensors'}),
    ('krea a/', '', {'a/krea.safetensors', 'a/deep/er/Krea_V2.safetensors'}),  # every word
    ('*.SAFETENSORS', '', {'a/krea.safetensors', 'a/deep/er/Krea_V2.safetensors', 'b/krea.safetensors'}),
    ('krea_v?.safetensors', '', {'a/deep/er/Krea_V2.safetensors'}),
    ('b/*', '', {'b/krea.safetensors', 'b/notes.txt'}),
    ('*.txt *.md', '', {'README.md', 'b/notes.txt', 'loras/x.txt'}),  # any of the patterns, as in the other filters
    ('*.safetensors v2', '', {'a/deep/er/Krea_V2.safetensors'}),
    ('lora', 'loras', set()),  # the folder that is open is no reason to match
    ('x', 'loras', {'loras/x.txt'}),
    ('er', 'a', {'a/deep/er/Krea_V2.safetensors'}),
])
def test_what_a_query_finds(mem, query, folder, hits):
    mem()
    found = searched(query, folder)
    assert set(paths(found.found)) == hits and found.complete and found.matched == len(hits)
    assert found.scanned == len([p for p in FILES if p.startswith(folder)])


@pytest.mark.parametrize('kind', ['model', 'bucket'])
def test_the_open_folder_and_all_below_it_is_searched(mem, kind):
    mem({**FILES, 'ab/krea.safetensors': b'not in a/'})
    assert paths(searched('krea', 'a', kind=kind).found) == ['a/deep/er/Krea_V2.safetensors', 'a/krea.safetensors']


@pytest.mark.parametrize('kind', ['model', 'bucket'])
def test_a_new_folder_that_is_not_on_the_hub_has_no_files(mem, kind):
    mem()
    found = searched('krea', 'made/just/now', kind=kind)
    assert (found.ended, found.scanned, found.found) == ('all', 0, [])


def test_hidden_files_are_left_out_as_in_the_folders_and_counted(mem):
    mem({'.git/krea': b'', 'a/.cache/deep/krea': b'', 'a/.krea': b'', 'a/krea.v': b'', '.x/other': b''})
    found = searched('krea', hidden=False)
    assert paths(found.found) == ['a/krea.v'] and found.hidden == 3 and found.matched == 1
    assert len(searched('krea', hidden=True).found) == 4
    assert paths(searched('krea', 'a/.cache', hidden=False).found) == ['a/.cache/deep/krea']  # it is the open folder


# ---------------------------------------------------------------- limits, Stop, errors

def test_the_scan_stops_at_its_limit_and_says_so(mem, monkeypatch):
    monkeypatch.setattr(search, 'SCAN_LIMIT', 25)
    api = mem([f'f{i:03d}' for i in range(100)], page=10)
    found = searched('f')
    assert (found.ended, found.scanned, len(found.found), found.complete) == ('limit', 25, 25, False)
    assert api.calls == ['page'] * 3, 'the pages behind the limit were asked for'
    mem([f'f{i:03d}' for i in range(25)], page=10)
    assert searched('f').ended == 'all', 'exactly as many files as the limit are all of them'


def test_more_matches_than_shown_are_counted(mem, monkeypatch):
    monkeypatch.setattr(search, 'SHOW_LIMIT', 10)
    mem([f'f{i:03d}' for i in range(40)])
    found = searched('f')
    assert (found.ended, found.matched, len(found.found), found.complete) == ('all', 40, 10, False)


def test_the_limits_are_the_ones_that_were_decided():
    assert (search.SCAN_LIMIT, search.SHOW_LIMIT) == (200_000, 5_000)


def test_stop_ends_it_at_once_and_nothing_changes_after_that(mem):
    api = mem([f'f{i:03d}' for i in range(100)], page=10)
    api.hold = 3
    s = search.Search(fs_of(), 'f')
    thread = threading.Thread(target=s.run)
    thread.start()
    assert api.held.wait(10)
    s.stop()
    before = (s.ended, s.scanned, s.matched, len(s.found), s.complete)
    assert before == ('stopped', 30, 30, 30, False)
    api.gate.set()
    thread.join(10)
    assert (s.ended, s.scanned, s.matched, len(s.found), s.complete) == before and len(api.calls) == 4


def test_a_search_that_breaks_off_keeps_what_it_has(mem):
    api = mem([f'f{i:03d}' for i in range(100)], page=10)
    api.broken_page = 2
    found = searched('f')
    assert (found.ended, found.scanned, len(found.found), found.complete) == ('failed', 20, 20, False)
    assert isinstance(found.error, ConnectionError)


@pytest.mark.parametrize('kind', ['model', 'bucket'])
def test_looking_again_drops_what_is_gone_and_does_not_search(mem, kind):
    api = mem({f'f{i:03d}': b'x' for i in range(20)})
    found = searched('f', kind=kind)
    del api.files['f003']
    api.files['f004'] = b'longer'
    api.files['f999'] = b'new'
    api.calls.clear()
    now = found.looked_at_again()
    assert set(api.calls) == {'info'} and len(now.found) == now.matched == 19 and not now.complete
    assert {e.path: e.size for e in now.found}['f004'] == 6 and 'f999' not in paths(now.found)


# ---------------------------------------------------------------- download

def picked(query='krea', kind='model') -> list[hub.Entry]:
    return searched(query, kind=kind).found


@pytest.mark.parametrize('kind', ['model', 'bucket'])
def test_the_zip_keeps_the_folders(mem, kind):
    """Two files have the same name: with the names alone one would take the place of the other."""
    mem()
    path, name = fs_of(kind).download_to_temp(picked(kind=kind))
    with zipfile.ZipFile(path) as z:
        assert {n: z.read(n) for n in z.namelist()} == {
            'a/krea.safetensors': b'one', 'a/deep/er/Krea_V2.safetensors': b'two', 'b/krea.safetensors': b'three'}
    assert name == 'r.zip'
    path, _ = fs_of(kind).download_to_temp(picked('krea a/', kind))
    with zipfile.ZipFile(path) as z:  # below the folder that all have in common
        assert sorted(z.namelist()) == ['deep/er/Krea_V2.safetensors', 'krea.safetensors']


def test_a_download_of_5000_found_files_can_be_saved_and_read_back(mem):
    """What Retry gets after a restart (unfinished.py)."""
    mem([f'data/part_{i // 100:03d}/sample_{i:06d}_with_quite_a_long_name.parquet' for i in range(5000)])
    entries = picked('parquet')
    redo = unfinished.make('download', 'model', 'u/r', None, paths=unfinished.paths_of(entries),
                           target=str(Path.cwd()), since=1.0)
    text = json.dumps(redo)
    assert len(text) < unfinished.MAX_BYTES / 10 and unfinished.checked(json.loads(text)) == redo
    assert redo['paths'] == [e.path for e in entries] and len(entries) == 5000
    again, _files, gone = fs_of().chosen_now(redo['paths'])
    assert paths(again) == paths(entries) and not gone


# ---------------------------------------------------------------- vast.ai and setup kits

def found_source(kind='model') -> vast.Source:
    return vast.Source.from_entries(kind, 'u/r', None, picked(kind=kind), base='')


@pytest.mark.parametrize('kind', ['model', 'bucket'])
def test_sent_files_keep_their_folders(mem, kind):
    mem()
    rows = vast.list_source_files(found_source(kind))
    assert {(p, rel) for p, _size, rel, _sum in rows} == {(p, p) for p in paths(picked())}
    flat = vast.list_source_files(vast.Source.from_entries(kind, 'u/r', None, picked(kind=kind)))
    assert sorted(rel for _p, _size, rel, _sum in flat) == ['Krea_V2.safetensors', 'krea.safetensors',
                                                            'krea.safetensors']  # what ticks in a folder still give


def test_without_paths_keeps_the_base(mem):
    mem()
    assert vast.without_paths(found_source(), {'a/krea.safetensors'}).base == ''


def old_reader(data: dict) -> None:
    """1.18.0 to 1.21.0 (kits.py): the first thing asked of a stored kit."""
    if data.get('v', 1) != 1:
        raise ValueError('This kit was saved by a newer version of the app.')


def test_a_kit_with_found_files_is_kept_and_refused_by_older_versions(mem, monkeypatch, tmp_path):
    mem()
    monkeypatch.setattr(config, '_settings', config.Settings())
    monkeypatch.setattr(config, 'settings_path', lambda: tmp_path / 'settings.json')
    plain = vast.Source('model', 'u/r', None, ['a'], ['a'])
    kits.save(kits.Kit('found', [plain, found_source()], 'keep'))
    kits.save(kits.Kit('plain', [plain], 'keep'))
    stored = {k['name']: k for k in json.loads((tmp_path / 'settings.json').read_text('utf-8'))['vast_kits']}
    assert stored['found']['v'] == 2 and stored['plain']['v'] == 1
    old_reader(stored['plain'])
    with pytest.raises(ValueError, match='newer version'):
        old_reader(stored['found'])
    assert 'base' not in stored['plain']['sources'][0], 'a kit that needs no base looks as it always did'
    again = kits.Kit.from_dict(stored['found'])
    assert again.sources == [plain, found_source()] and again.sources[1].base == '' and again.sources[0].base is None
    assert again.to_dict() == stored['found']  # saved again: the same


@pytest.mark.parametrize(('v', 'base'), [(1, ''), (2, None), (3, ''), (2, 5), (2, ['a'])])
def test_a_kit_whose_version_and_base_do_not_fit_is_not_guessed_at(v, base):
    source = {'kind': 'model', 'repo_id': 'u/r', 'revision': None, 'paths': ['a/x'], 'dirs': []}
    if base is not None:
        source['base'] = base
    with pytest.raises(ValueError):
        kits.Kit.from_dict({'v': v, 'name': 'k', 'sources': [source]})


# ---------------------------------------------------------------- delete

@pytest.mark.parametrize('kind', ['model', 'bucket'])
def test_delete_leaves_what_changed_since_the_search(mem, kind):
    api = mem()
    entries = picked(kind=kind)
    api.files['b/krea.safetensors'] = b'THREE'  # same size
    del api.files['a/krea.safetensors']
    api.files['c/krea.safetensors'] = b'new since'
    done = fs_of(kind).delete_as_listed(entries, 'gone')
    assert paths(done.files) == ['a/deep/er/Krea_V2.safetensors']
    assert paths(done.changed) == ['b/krea.safetensors'] and paths(done.gone) == ['a/krea.safetensors']
    assert set(FILES) - set(api.files) == {'a/deep/er/Krea_V2.safetensors', 'a/krea.safetensors'}
    assert 'c/krea.safetensors' in api.files and len(api.commits) == 1
    assert search.deleted_text(done) == ('Deleted 1 file(s)', (
        '1 file(s) changed on the Hub since the search and were left, e.g. "b/krea.safetensors". '
        '1 file(s) were gone already, e.g. "a/krea.safetensors".'))


@pytest.mark.parametrize('kind', ['model', 'bucket'])
def test_delete_with_nothing_left_to_delete_sends_nothing(mem, kind):
    api = mem()
    entries = picked(kind=kind)
    for e in entries:
        del api.files[e.path]
    done = fs_of(kind).delete_as_listed(entries, 'gone')
    assert not done.files and len(done.gone) == 3 and not api.commits
    assert search.deleted_text(done)[0] == 'Nothing was deleted'


def test_a_commit_in_the_middle_of_a_delete_stops_all_of_it(mem):
    api = mem()
    entries = picked()
    api.before_commit = lambda: api.files.update({'b/krea.safetensors': b'other'})
    with pytest.raises(ValueError, match='new commit meanwhile, so nothing was deleted. Press Delete again'):
        fs_of().delete_as_listed(entries, 'gone')
    assert set(api.files) == set(FILES)


def test_deleted_text_of_a_pull_request():
    done = hub.Deleted([hub.Entry('a', False)], [], [])
    assert search.deleted_text(done, True) == ('Opened a pull request that deletes 1 file(s)', '')


def test_a_transfer_of_found_files_writes_them_into_their_folders(mem, tmp_path):
    mem()
    entries = picked(kind='bucket')
    spec = transfers.make('download', 'bucket', 'u/r', None, entries=entries, target=tmp_path / 'dl')
    transfers.perform(spec, Job(1, 't'), tmp_path)
    got = {p.relative_to(tmp_path / 'dl').as_posix(): p.read_bytes() for p in (tmp_path / 'dl').rglob('*')
           if p.is_file()}
    assert got == {p: FILES[p] for p in paths(entries)}


# ---------------------------------------------------------------- names that differ in case only

def sync_plan(api, *names):
    ops = [SimpleNamespace(action='download', path=n) for n in names]
    api.sync_bucket = lambda *a, **kw: SimpleNamespace(operations=ops)


@pytest.mark.parametrize('how', ['folder', 'zip', 'whole folder', 'copy to a repo', 'sync'])
@pytest.mark.parametrize('kind', ['model', 'bucket'])
def test_windows_does_not_take_two_files_that_differ_in_case_only(mem, tmp_path, monkeypatch, kind, how):
    if kind == 'model' and how in ('copy to a repo', 'sync'):
        pytest.skip('not through this computer')
    monkeypatch.setattr(hub, '_on_windows', lambda: True)
    api = mem({'x/Lora/a.bin': b'one', 'x/b.bin': b'2', 'x/lora/A.bin': b'two'})
    monkeypatch.setattr(api, 'hf_hub_download', lambda *a, **kw: pytest.fail('downloaded'))
    monkeypatch.setattr(api, 'download_bucket_files', lambda *a, **kw: pytest.fail('downloaded'))
    sync_plan(api, *api.files)
    fs = fs_of(kind)
    entries = [hub.Entry('x', True, raw=object())] if how == 'whole folder' else fs.list_files()
    with pytest.raises(ValueError, match='Nothing was downloaded: "x/Lora/a.bin" and "x/lora/A.bin" differ only in'):
        if how == 'zip':
            fs.download_to_temp(entries)
        elif how == 'copy to a repo':
            fs.copy_to(entries, 'model', 'u/other', '')
        elif how == 'sync':
            fs.sync(str(tmp_path), '', 'down', False, None, None, 'plan')
        else:
            fs.download(entries, tmp_path / 'dl')
    assert not [p for p in tmp_path.rglob('*') if p.is_file()]


@pytest.mark.parametrize('here', ['skip', 'delete'])
def test_a_sync_does_not_write_over_a_local_file_that_differs_in_case_only(mem, tmp_path, monkeypatch, here):
    api = mem({'a': b''})
    ops = [SimpleNamespace(action=here, path='Lora.bin'), SimpleNamespace(action='download', path='lora.bin')]
    api.sync_bucket = lambda *a, **kw: SimpleNamespace(operations=ops)
    fs = fs_of('bucket')
    monkeypatch.setattr(hub, '_on_windows', lambda: False)  # the tests run on Windows too
    fs.sync(str(tmp_path), '', 'down', False, None, None, 'plan')
    monkeypatch.setattr(hub, '_on_windows', lambda: True)
    with pytest.raises(ValueError, match='"Lora.bin" and "lora.bin" differ only in'):
        fs.sync(str(tmp_path), '', 'down', False, None, None, 'plan')


def test_one_of_two_such_files_and_other_systems_are_as_before(monkeypatch):
    monkeypatch.setattr(hub, '_on_windows', lambda: True)
    hub.refuse_same_names(['a/x', 'a/y', 'a/x', 'b/x'])
    monkeypatch.setattr(hub, '_on_windows', lambda: False)
    hub.refuse_same_names(['a/x', 'A/x'])


# ---------------------------------------------------------------- a pause

def test_a_paused_search_asks_for_nothing_and_goes_on_or_stops(mem):
    for stop in (False, True):
        api = mem([f'f{i:03d}' for i in range(30)], page=10)
        api.hold = 1
        s = search.Search(fs_of(), 'f')
        thread = threading.Thread(target=s.run, daemon=True)
        thread.start()
        assert api.held.wait(5)
        s.pause(True)
        api.gate.set()
        thread.join(0.2)
        assert thread.is_alive() and api.calls == ['page', 'page']
        s.stop() if stop else s.pause(False)
        thread.join(5)
        assert not thread.is_alive() and s.ended == ('stopped' if stop else 'all')
        assert len(api.calls) == (2 if stop else 3)
        s.pause(True)
        assert s._go.is_set(), 'nothing to pause any more'
