"""The links to a file that a file action took away are broken at once, as after a rescan, and lead to a file again when it
comes back."""
import os
import time

import pytest

from rulz_model_library import sources
from rulz_model_library.config import Root, Settings
from rulz_model_library.index import LINK_LOST, Index
from rulz_model_library.service import Library


def idle(lib):
    end = time.time() + 30
    while lib.action_status()['running'] or lib.scan_status()['running'] or lib.hash_status()['running']:
        assert time.time() < end, 'timed out waiting'
        time.sleep(0.01)


@pytest.fixture
def linked(tmp_path, monkeypatch, make_st):
    """(lib, real, link): `real` in one source and a link to it in another, both listed and hashed."""
    monkeypatch.setattr(sources, 'detect_roots', lambda s, wsl=True, cancel=None: [])
    real, link = tmp_path / 'train' / 'face.safetensors', tmp_path / 'comfy' / 'loras' / 'face.safetensors'
    make_st(real, {'x.lora_A.weight': ('F32', [64])})
    link.parent.mkdir(parents=True)
    (tmp_path / 'train' / 'sub').mkdir()
    try:
        os.symlink(real, link)
    except (OSError, NotImplementedError):
        pytest.skip('links cannot be made here')
    lib = Library(Settings(roots=[Root('a', 'Comfy', 'win', str(tmp_path / 'comfy'), 'custom'),
                                  Root('b', 'Train', 'win', str(tmp_path / 'train'), 'custom')], hash_auto=False),
                  data_dir=tmp_path / 'data')
    assert lib._ready.wait(20)
    lib.rescan()
    idle(lib)
    lib.start_hashing()
    idle(lib)
    yield lib, real, link
    lib.close()


def key(path):
    return 'win:' + str(path)


def act(lib, what, *args):
    getattr(lib, what)(*args)
    idle(lib)
    last = lib.action_status()['last']
    assert last['ok'], last['message']


def looks(lib):
    """What the page shows of the library: the totals, the duplicate groups, and each file's size, flags and state."""
    return lib.totals(), len(lib.duplicates()), \
        {r['path']: (r['size'], r['flags'], r['hash_state'], r['actions_allowed']) for r in lib.files()}


@pytest.mark.parametrize('what, args', [('rename', ('new.safetensors',)), ('move', ('b', 'sub')), ('delete', ())])
def test_a_link_is_broken_as_soon_as_its_file_is_gone(linked, what, args):
    lib, real, link = linked
    assert lib.totals()['duplicate_bytes'] == 0 and lib.duplicates() == []
    act(lib, what, key(real), *args)
    row = lib.file(key(link))
    assert row['flags'] == ['damaged?'] and row['size'] == 0 and row['error'] == LINK_LOST
    now = looks(lib)
    assert now[0]['duplicate_bytes'] == 0 and now[1] == 0
    lib.rescan()
    idle(lib)
    assert looks(lib) == now  # nothing was left for the rescan to put right


def test_deleting_one_of_two_copies_leaves_no_duplicate_behind(linked, tmp_path):
    lib, real, link = linked
    copy = tmp_path / 'train' / 'copy.safetensors'
    copy.write_bytes(real.read_bytes())
    lib.rescan()
    idle(lib)
    lib.start_hashing()
    idle(lib)
    assert len(lib.duplicates()) == 1
    act(lib, 'delete', key(real))
    assert lib.duplicates() == [] and lib.file(key(copy))['flags'] == []


def test_the_link_is_whole_again_when_its_file_comes_back(linked):
    lib, real, link = linked
    before = lib.file(key(link))
    act(lib, 'rename', key(real), 'new.safetensors')
    act(lib, 'rename', key(real.with_name('new.safetensors')), real.name)
    assert lib.file(key(link)) == before
    act(lib, 'delete', key(real))
    assert lib.file(key(link))['size'] == 0
    act(lib, 'restore', lib.held()[0]['entry'])
    assert lib.file(key(link)) == before


def test_another_file_at_the_old_place_does_not_make_the_link_look_checked(linked, make_st):
    lib, real, link = linked
    other = make_st(real.with_name('other.safetensors'), {'x.lora_A.weight': ('F32', [64])}, payload=b'o' * 256)
    os.utime(other, (1_600_000_000, 1_600_000_000))  # the same size, another file
    assert other.stat().st_size == real.stat().st_size
    lib.rescan()
    idle(lib)
    act(lib, 'rename', key(real), 'new.safetensors')
    act(lib, 'rename', key(other), real.name)
    assert lib.file(key(link))['error'] == LINK_LOST  # the next scan reads it
    lib.rescan()
    idle(lib)
    row = lib.file(key(link))
    assert row['size'] == real.stat().st_size and row['hash_state'] != 'done'


def test_renaming_the_link_itself_leaves_the_file_as_it_is(linked):
    lib, real, link = linked
    before = lib.file(key(real))
    act(lib, 'rename', key(link), 'alias.safetensors')
    assert lib.file(key(real)) == before
    assert lib.file(key(link.with_name('alias.safetensors')))['flags'] == [] and lib.duplicates() == []


def test_links_of_the_other_side_and_damaged_files(tmp_path):
    ix = Index(tmp_path / 'i.sqlite')

    def put(side, path, real, link=True, ok=True):
        ix.upsert_file({'key': side + ':' + path, 'side': side, 'path': path, 'name': 'n', 'folder': '/', 'root_id': 'r',
                        'root_label': 'R', 'rel': 'n', 'size': 9, 'mtime': 5.0, 'format': 'gguf', 'kind': 'llm',
                        'is_link': link, 'real_path': real, 'header_ok': ok, 'error': '' if ok else 'cut'}, 1)

    put('wsl', '/home/u/a.gguf', '/mnt/d/m/a.gguf')
    put('win', 'E:\\l\\bad.gguf', 'D:\\m\\a.gguf', ok=False)
    put('win', 'D:\\m\\a.gguf', 'D:\\m\\a.gguf', link=False)
    ix.set_hash('wsl', '/mnt/d/m/a.gguf', 'a' * 64, 9, 5.0)
    names = Library._link_names('win', 'D:\\m\\a.gguf')
    assert names == [('win', 'D:\\m\\a.gguf'), ('wsl', '/mnt/d/m/a.gguf')]
    assert Library._link_names('wsl', '/mnt/d/m/a.gguf') == list(reversed(names))
    assert Library._link_names('wsl', '/home/u/a.gguf') == [('wsl', '/home/u/a.gguf')]
    for where in names:
        ix.links_lost(*where)
    good, bad = ix.get('wsl:/home/u/a.gguf'), ix.get('win:E:\\l\\bad.gguf')
    assert (good['size'], good['header_ok'], good['hash_state'], good['error']) == (0, False, 'stale', LINK_LOST)
    assert bad['size'] == 0 and not bad['header_ok'] and bad['error'] not in ('', LINK_LOST)
    assert ix.get('win:D:\\m\\a.gguf')['size'] == 9  # not a link
    rev = ix.revision
    for where in names:
        ix.links_lost(*where)
    assert ix.revision == rev  # nothing left to change: the page does not read everything again
    for where in names:
        ix.links_back(*where, 9, 5.0)
    good = ix.get('wsl:/home/u/a.gguf')
    assert (good['size'], good['header_ok'], good['hash_state'], good['error']) == (9, True, 'done', '')
    assert not ix.get('win:E:\\l\\bad.gguf')['header_ok']  # a damaged file never looks healthy again without a scan
    ix.close()
