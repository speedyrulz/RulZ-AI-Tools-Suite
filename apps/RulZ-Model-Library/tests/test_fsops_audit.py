"""0.3 audit fixes of the code that moves, holds and permanently deletes model files (B34-B37).

B34: the auto-empty deletes only the very files that were held (journal identity).
B35: a cross-drive copy copies only the side files the user confirmed (identity checked around their hash pass).
B36: a hold whose final journal update failed says so (delete and cross-drive move).
B37: an incomplete entry (stuck in 'moving', or with files missing) can be restored but never emptied.

fsops runs on temp folders; the Library tests use the isolation of conftest.py (temp holding folders, no auto-empty
at start)."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import pytest

from rulz_model_library import fsops, sources
from rulz_model_library.config import Root, Settings
from rulz_model_library.fsops import OpError
from rulz_model_library.service import Library


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def req(op, **kw):
    kw.update(op=op, side='win' if sys.platform.startswith('win') else 'wsl')
    return kw


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / 'root'
    (root / 'loras').mkdir(parents=True)
    model = root / 'loras' / 'face.safetensors'
    model.write_bytes(b'model-bytes' * 1000)
    (root / 'loras' / 'face.preview.png').write_bytes(b'png')
    (root / 'loras' / 'face.json').write_bytes(b'{}')
    other = tmp_path / 'other-root'
    other.mkdir()
    return {'root': root, 'model': model, 'other': other, 'holding': tmp_path / 'holding', 'tmp': tmp_path}


def expect(p):
    st = os.stat(p)
    return {'expect_size': st.st_size, 'expect_mtime': st.st_mtime}


def hold(tree):
    r = fsops.run_op(req('hold', path=str(tree['model']), holding=str(tree['holding']), root_id='r1',
                         reason='delete', sha256='ab' * 32, roots=[str(tree['root'])], **expect(tree['model'])))
    assert 'warning' not in r
    return r['id']


def swap_same_size_and_time(path: Path, data: bytes = None) -> None:
    """Put a different file at path with the same size and mtime (only the inode differs): made under a temporary
    name while the old one still exists (so it cannot get the old inode number back), then renamed over it."""
    st = os.stat(path)
    tmp = path.with_name(path.name + '.swap')
    tmp.write_bytes(path.read_bytes() if data is None else data)
    os.utime(tmp, ns=(st.st_atime_ns, st.st_mtime_ns))
    os.replace(tmp, path)
    st2 = os.stat(path)
    assert st2.st_size == st.st_size and st2.st_mtime_ns == st.st_mtime_ns and st2.st_ino != st.st_ino


def journal(tree, eid):
    return tree['holding'] / (eid + '.json')


def edit_journal(tree, eid, change):
    p = journal(tree, eid)
    j = json.loads(p.read_text(encoding='utf-8'))
    change(j)
    p.write_text(json.dumps(j), encoding='utf-8')


def empty(tree, eid, **kw):
    return fsops.run_op(req('empty', holding=str(tree['holding']), ids=[eid], **kw))['results'][0]


def auto_empty(tree, eid):
    """The auto-empty of an entry held an hour ago, with a cutoff a minute ago. Not 'held now, cutoff in 5 s': the
    auto-empty refuses an entry held in the future, and the WSL clock can step back a few seconds (measured: -2.9 s,
    several times in 10 minutes), which made those tests fail now and then."""
    edit_journal(tree, eid, lambda j: j.update(held_at=time.time() - 3600))
    return empty(tree, eid, older_than=time.time() - 60)


def listed(tree, eid):
    (e,) = [x for x in fsops.run_op(req('held-list', holding=str(tree['holding'])))['entries'] if x['id'] == eid]
    return e


# ---------------------------------------------------------------- B34: auto-empty bound to the held identity

def test_auto_empty_leaves_an_entry_whose_file_was_swapped(tree):
    """A different file under a held name (same size and time, other inode) is never removed by the auto-empty.
    Fails on the old code: it checked only that each name was there, and deleted the stranger."""
    eid = hold(tree)
    entry = tree['holding'] / eid
    stranger = entry / 'face.json'
    swap_same_size_and_time(stranger, b'[]')
    r = auto_empty(tree, eid)
    assert r['ok'] is False and r['code'] == 'changed'
    assert sorted(os.listdir(entry)) == ['face.json', 'face.preview.png', 'face.safetensors']
    assert stranger.read_bytes() == b'[]' and journal(tree, eid).exists()
    # the Holding tab says why (and the Library's auto-empty skips entries with a problem)
    e = listed(tree, eid)
    assert e['state'] == 'held' and 'changed since' in e['problem'] and 'face.json' in e['problem']
    # Empty by the user stays bound to what the user confirmed (the files as they are now)
    exp = {eid: [dict(f['ident'], name=f['name']) for f in e['files']]}
    r = empty(tree, eid, expect=exp)
    assert r['ok'] and not entry.exists() and not journal(tree, eid).exists()


def test_auto_empty_leaves_an_entry_whose_journal_has_no_identity(tree):
    """An old journal without 'ident': the auto-empty cannot tell the held files, so it leaves the entry alone.
    Fails on the old code (it removed it)."""
    eid = hold(tree)

    def drop(j):
        for f in j['files']:
            del f['ident']
    edit_journal(tree, eid, drop)
    r = auto_empty(tree, eid)
    assert r['ok'] is False and r['code'] == 'changed'
    assert len(os.listdir(tree['holding'] / eid)) == 3
    assert 'not removed automatically' in listed(tree, eid)['problem']


def test_auto_empty_removes_an_unchanged_entry(tree):
    eid = hold(tree)
    assert listed(tree, eid)['problem'] == ''
    r = auto_empty(tree, eid)
    assert r['ok'] and r['freed'] > 0 and os.listdir(tree['holding']) == []


def test_auto_empty_ignores_the_device_number_of_the_journal(tree):
    """On WSL2 the distro disk can come back as another device after a restart: a journal whose dev differs but
    whose size, mtime_ns and inode match is auto-emptied (the delete-time check binds to the device found now).
    Fails on the version that compared st_dev."""
    eid = hold(tree)

    def other_dev(j):
        for f in j['files']:
            f['ident']['dev'] += 1
    edit_journal(tree, eid, other_dev)
    assert listed(tree, eid)['problem'] == ''
    r = auto_empty(tree, eid)
    assert r['ok'] and r['freed'] > 0 and os.listdir(tree['holding']) == []


def test_auto_empty_rechecks_the_journal_identity_at_the_delete(tree, monkeypatch):
    """The checks after the eligibility check (the file list, the re-check right before each delete) compare with
    the journal identity, not with a later lstat: a file swapped in after the eligibility check is left. Fails on
    the old code, which bound the delete to the lstat of the swapped-in file."""
    eid = hold(tree)
    entry = tree['holding'] / eid
    real = fsops._check_entry_files

    def swap_then_list(j, lstat_name):
        swap_same_size_and_time(entry / 'face.safetensors', b'x' * len(b'model-bytes' * 1000))
        return real(j, lstat_name)
    monkeypatch.setattr(fsops, '_check_entry_files', swap_then_list)
    r = auto_empty(tree, eid)
    assert r['ok'] is False and r['code'] == 'changed'
    assert (entry / 'face.safetensors').read_bytes().startswith(b'xxx')
    assert sorted(os.listdir(entry)) == ['face.json', 'face.preview.png', 'face.safetensors']


# ---------------------------------------------------------------- B35: copy checks the confirmed side files

def copy_req(tree):
    data = tree['model'].read_bytes()
    folder = tree['model'].parent
    verify = [dict(fsops.ident_of(str(folder / n)), name=n)
              for n in ('face.safetensors', 'face.preview.png', 'face.json')]
    return req('copy', src=str(tree['model']), dest_dir=str(tree['other'] / 'loras'), op_id='0123456789ab',
               sha256=sha(data), roots=[str(tree['root']), str(tree['other'])], verify=verify,
               **expect(tree['model']))


def test_copy_refuses_a_side_file_swapped_after_the_check(tree, monkeypatch):
    """Fails on the old code: the side file swapped in after the identity check was hashed and copied."""
    real = fsops._verifier

    def check_then_swap(paths, verify):
        out = real(paths, verify)
        swap_same_size_and_time(tree['model'].parent / 'face.json', b'[]')
        return out
    monkeypatch.setattr(fsops, '_verifier', check_then_swap)
    with pytest.raises(OpError) as e:
        fsops.run_op(copy_req(tree))
    assert e.value.code == 'changed' and 'face.json' in e.value.message
    assert not (tree['other'] / 'loras').exists() or os.listdir(tree['other'] / 'loras') == []


@pytest.mark.skipif(sys.platform.startswith('win'), reason='Windows refuses to replace a file that is open for reading')
def test_copy_refuses_a_side_file_swapped_while_it_is_hashed(tree, monkeypatch):
    """Swapped during the side file's own hash pass (same size and time, so the old size/mtime re-check passed).
    Fails on the old code."""
    real = fsops._readinto
    done = {'swapped': False}

    def read_then_swap(f, buf, phase):
        n = real(f, buf, phase)
        if phase == 'hash' and not done['swapped'] and os.path.basename(f.name) == 'face.json':
            done['swapped'] = True
            swap_same_size_and_time(tree['model'].parent / 'face.json')
        return n
    monkeypatch.setattr(fsops, '_readinto', read_then_swap)
    with pytest.raises(OpError) as e:
        fsops.run_op(copy_req(tree))
    assert done['swapped'] and e.value.code == 'changed'
    assert not (tree['other'] / 'loras').exists() or os.listdir(tree['other'] / 'loras') == []


def test_copy_with_unchanged_confirmed_files_still_works(tree):
    r = fsops.run_op(copy_req(tree))
    assert sorted(os.listdir(tree['other'] / 'loras')) == ['face.json', 'face.preview.png', 'face.safetensors']
    assert len(r['sources']) == 3


def test_sha256_file_without_an_identity_is_unchanged(tree):
    p = tree['model'].parent / 'face.json'
    swap_same_size_and_time(p)
    assert fsops.sha256_file(str(p))[0] == sha(b'{}')


# ---------------------------------------------------------------- B37: incomplete entries are never emptied

def test_empty_refuses_an_entry_stuck_in_moving_but_restore_puts_it_back(tree):
    """Fails on the old code: Empty removed the files of a half-finished hold for good."""
    eid = hold(tree)
    edit_journal(tree, eid, lambda j: j.update(state='moving'))
    r = empty(tree, eid)
    assert r['ok'] is False and r['code'] == 'incomplete'
    assert len(os.listdir(tree['holding'] / eid)) == 3
    fsops.run_op(req('restore', holding=str(tree['holding']), id=eid, roots=[str(tree['root'])]))
    assert tree['model'].exists() and not (tree['holding'] / eid).exists()


def test_a_held_entry_with_a_file_missing_is_left_by_the_auto_empty_but_can_be_emptied_by_hand(tree):
    """The auto-empty leaves it; Empty by the user removes what is there, then the journal (contract: retry)."""
    eid = hold(tree)
    os.unlink(tree['holding'] / eid / 'face.json')
    r = auto_empty(tree, eid)
    assert r['ok'] is False and r['code'] == 'changed' and len(os.listdir(tree['holding'] / eid)) == 2
    e = listed(tree, eid)
    exp = {eid: [dict(f['ident'], name=f['name']) for f in e['files'] if f['present']]}
    r = empty(tree, eid, expect=exp)
    assert r['ok'] and sorted(r['removed']) == ['face.preview.png', 'face.safetensors']
    assert os.listdir(tree['holding']) == []


def test_a_held_entry_with_a_file_missing_can_still_be_restored(tree):
    eid = hold(tree)
    os.unlink(tree['holding'] / eid / 'face.json')
    plan = fsops.run_op(req('restore', holding=str(tree['holding']), id=eid, roots=[str(tree['root'])]))
    assert plan['skipped'] == ['face.json']
    assert tree['model'].exists() and (tree['root'] / 'loras' / 'face.preview.png').exists()


def test_a_held_entry_with_no_files_or_no_folder_left_can_be_emptied_and_its_journal_goes(tree):
    eid = hold(tree)
    for n in os.listdir(tree['holding'] / eid):
        os.unlink(tree['holding'] / eid / n)
    r = empty(tree, eid, expect={eid: []})
    assert r['ok'] and r['removed'] == [] and os.listdir(tree['holding']) == []
    eid = hold_again(tree)
    for n in os.listdir(tree['holding'] / eid):
        os.unlink(tree['holding'] / eid / n)
    os.rmdir(tree['holding'] / eid)
    r = empty(tree, eid)
    assert r['ok'] and not journal(tree, eid).exists()


def test_a_half_finished_empty_can_be_retried(tree, monkeypatch):
    """An Empty that stopped after its first delete (a locked file) leaves the entry 'held' with files missing:
    the next Empty removes the rest and the journal."""
    eid = hold(tree)
    calls = {'n': 0}
    if sys.platform.startswith('win'):
        real = fsops._win_delete_if_same

        def flaky(path, want):
            calls['n'] += 1
            if calls['n'] == 2:
                raise PermissionError(13, 'locked', path)
            return real(path, want)
        monkeypatch.setattr(fsops, '_win_delete_if_same', flaky)
    else:
        real = os.unlink

        def flaky(path, *a, **kw):
            if kw.get('dir_fd') is not None and path in ('face.safetensors', 'face.preview.png', 'face.json'):
                calls['n'] += 1
                if calls['n'] == 2:
                    raise PermissionError(13, 'locked', path)
            return real(path, *a, **kw)
        monkeypatch.setattr(fsops.os, 'unlink', flaky)
    r = empty(tree, eid)
    assert r['ok'] is False and calls['n'] == 2  # (only the second delete fails: later calls go through)
    assert len(os.listdir(tree['holding'] / eid)) == 2
    r = empty(tree, eid)
    assert r['ok'] and len(r['removed']) == 2 and os.listdir(tree['holding']) == []


def hold_again(tree):
    """Put the model back in place (new files) and hold it again."""
    tree['model'].write_bytes(b'model-bytes' * 1000)
    (tree['root'] / 'loras' / 'face.json').write_bytes(b'{}')
    return hold(tree)


# ---------------------------------------------------------------- the Library (B36, B37)

def wait_until(cond, timeout=20.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    raise AssertionError('timed out waiting')


def wait_action(lib):
    wait_until(lambda: not lib.action_status()['running'])
    return lib.action_status()


@pytest.fixture
def libs(tmp_path, monkeypatch):
    monkeypatch.setattr(sources, 'detect_roots', lambda s, wsl=True, cancel=None: [])
    made = []

    def make(roots, **kw):
        lib = Library(Settings(roots=roots, hash_auto=False, **kw), data_dir=tmp_path / 'data')
        made.append(lib)
        return lib

    yield make
    for lib in made:
        lib.close()


@pytest.fixture
def ltree(tmp_path, make_st):
    a = tmp_path / 'models'
    b = tmp_path / 'more'
    make_st(a / 'loras' / 'face.safetensors', {'x.lora_A.weight': ('F32', [64])})
    (a / 'loras' / 'face.preview.png').write_bytes(b'png')
    (a / 'loras' / 'face.json').write_bytes(b'{}')
    b.mkdir()
    return {'a': a, 'b': b, 'face': a / 'loras' / 'face.safetensors',
            'hold': Path(os.environ['RULZ_ML_HOLDING_WIN'])}


def lroots(t):
    return [Root('win-a', 'Models A', 'win', str(t['a']), 'custom'),
            Root('win-b', 'Models B', 'win', str(t['b']), 'comfyui')]


def started(lib):
    lib.rescan()
    wait_until(lambda: not lib.scan_status()['running'])
    lib.start_hashing()
    wait_until(lambda: not lib.hash_status()['running'])


def fail_the_journal_update(monkeypatch):
    real = fsops._write_journal

    def write(holding, eid, data, create):
        if not create:
            raise OSError(28, 'No space left on device')
        return real(holding, eid, data, create)
    monkeypatch.setattr(fsops, '_write_journal', write)


win_only = pytest.mark.skipif(not sys.platform.startswith('win'), reason='the Library tests use Windows roots')


@win_only
def test_delete_says_when_the_journal_update_failed(libs, ltree, monkeypatch):
    """Fails on the old code: the message said only 'Moved to the holding folder'."""
    lib = libs(lroots(ltree), holding_days=30)
    started(lib)
    fail_the_journal_update(monkeypatch)
    lib.delete('win:' + str(ltree['face']))
    last = wait_action(lib)['last']
    (h,) = lib.held()
    assert last['ok'] and h['state'] == 'moving'
    assert 'could not be updated' in last['message'] and h['id'] in last['message'] and 'Restore' in last['message']


@win_only
def test_cross_drive_move_says_when_the_journal_update_failed(libs, ltree, monkeypatch):
    """Fails on the old code (the warning was dropped)."""
    monkeypatch.setattr(fsops, 'same_fs', lambda a, b: False)
    lib = libs(lroots(ltree))
    started(lib)
    fail_the_journal_update(monkeypatch)
    lib.move('win:' + str(ltree['face']), 'win-b', 'x')
    last = wait_action(lib)['last']
    assert last['ok'], last
    (h,) = lib.held()
    assert (ltree['b'] / 'x' / 'face.safetensors').exists() and h['state'] == 'moving'
    assert 'could not be updated' in last['message'] and h['id'] in last['message']


@win_only
def test_the_library_refuses_empty_for_an_entry_stuck_in_moving_but_allows_restore(libs, ltree):
    """Fails on the old code: 'emptiable' was True and the Empty plan was ok."""
    lib = libs(lroots(ltree), holding_days=30)
    started(lib)
    lib.delete('win:' + str(ltree['face']))
    assert wait_action(lib)['last']['ok']
    (h,) = lib.held()
    p = ltree['hold'] / (h['id'] + '.json')
    j = json.loads(p.read_text(encoding='utf-8'))
    j['state'] = 'moving'
    p.write_text(json.dumps(j), encoding='utf-8')
    (h,) = lib.held()
    assert h['emptiable'] is False and h['problem']
    plan = lib.plan_action('empty', entry=h['entry'])
    assert plan['ok'] is False and 'Empty is switched off' in plan['refusal']
    assert [p['ok'] for p in lib.plan_empty_entries([h['entry']])] == [False]  # Empty all skips it
    with pytest.raises(ValueError):
        lib.empty([h['entry']])
    assert len(os.listdir(ltree['hold'] / h['id'])) == 3
    assert lib.plan_action('restore', entry=h['entry'])['ok']
    lib.restore(h['entry'])
    assert wait_action(lib)['last']['ok']
    assert ltree['face'].exists() and lib.held() == []


@win_only
def test_the_library_empties_a_held_entry_with_a_file_missing_by_hand(libs, ltree):
    lib = libs(lroots(ltree), holding_days=30)
    started(lib)
    lib.delete('win:' + str(ltree['face']))
    assert wait_action(lib)['last']['ok']
    (h,) = lib.held()
    os.unlink(ltree['hold'] / h['id'] / 'face.json')
    (h,) = lib.held()
    assert h['emptiable'] is True and 'missing' in h['problem']
    assert lib.plan_action('empty', entry=h['entry'])['ok']
    lib.empty([h['entry']])
    assert wait_action(lib)['last']['ok']
    assert lib.held() == [] and os.listdir(ltree['hold']) == []


# ---------------------------------------------------------------- real_path after a file action (item 6)

def _link_folder(link: Path, target: Path) -> bool:
    try:
        if sys.platform.startswith('win'):
            import _winapi
            _winapi.CreateJunction(str(target), str(link))
        else:
            os.symlink(str(target), str(link), target_is_directory=True)
        return True
    except (OSError, AttributeError, NotImplementedError):
        return False


@win_only
def test_a_rename_under_a_junction_root_stores_the_resolved_real_path(libs, ltree, tmp_path):
    """Fails on the old code: the row got real_path = the unresolved path until the next scan."""
    real_root = ltree['a']
    link = tmp_path / 'models-link'
    if not _link_folder(link, real_root):
        pytest.skip('cannot make a junction here')
    lib = libs([Root('win-a', 'Models A', 'win', str(link), 'custom')])
    started(lib)
    key = 'win:' + str(link / 'loras' / 'face.safetensors')
    before = lib.file(key)
    want_before = os.path.join(os.path.realpath(str(real_root / 'loras')), 'face.safetensors')
    assert before['real_path'] == want_before  # what the scan stores (headers.model_file_item)
    lib.rename(key, 'smile.safetensors')
    assert wait_action(lib)['last']['ok']
    row = lib.file('win:' + str(link / 'loras' / 'smile.safetensors'))
    assert row['real_path'] == os.path.join(os.path.realpath(str(real_root / 'loras')), 'smile.safetensors')
    lib.move('win:' + str(link / 'loras' / 'smile.safetensors'), 'win-a', 'sub')
    assert wait_action(lib)['last']['ok']
    row = lib.file('win:' + str(link / 'sub' / 'smile.safetensors'))
    assert row['real_path'] == os.path.join(os.path.realpath(str(real_root)), 'sub', 'smile.safetensors')


def test_row_fields_for_a_wsl_file_seen_from_windows(libs, monkeypatch):
    """The operation's own real path when it gave one; else (no way to resolve a WSL path on Windows) the row's
    previous real_path, never the unresolved one; a link keeps its target's."""
    lib = libs([])
    monkeypatch.setattr(fsops, 'IS_WINDOWS', True)
    root = Root('wsl-a', 'WSL', 'wsl', '/home/u/models', 'custom')
    row = {'real_path': '/data/models/old.safetensors', 'is_link': False}
    f = lib._row_fields('wsl', '/home/u/models/new.safetensors', root, row, '/data/models/new.safetensors')
    assert f['real_path'] == '/data/models/new.safetensors' and f['rel'] == 'new.safetensors'
    f = lib._row_fields('wsl', '/home/u/models/new.safetensors', root, row)
    assert f['real_path'] == '/data/models/old.safetensors'
    f = lib._row_fields('wsl', '/home/u/models/new.safetensors', root, dict(row, is_link=True), '/x')
    assert f['real_path'] == '/data/models/old.safetensors'


def test_the_operations_report_the_resolved_path(tree, tmp_path):
    link = tmp_path / 'root-link'
    if not _link_folder(link, tree['root']):
        pytest.skip('cannot make a folder link here')
    p = link / 'loras' / 'face.safetensors'
    r = fsops.run_op(req('rename', path=str(p), new_name='smile.safetensors', roots=[str(link)], **expect(p)))
    assert r['real_path'] == os.path.join(os.path.realpath(str(tree['root'] / 'loras')), 'smile.safetensors')


# ---------------------------------------------------------------- the Holding tab's Empty button (item 3)
# (last in this file: NiceGUI's user_simulation takes the package out of sys.modules)

def test_the_holding_tab_switches_empty_off_for_an_entry_that_cannot_be_emptied():
    import asyncio
    from nicegui import ui
    from nicegui.testing import user_simulation
    from test_ui_actions import _page, held_entry
    from test_ui_pages import FakeLibrary

    def row_buttons(tab, label):
        return [el for el in tab._list_box.descendants() if isinstance(el, ui.button) and el.text == label]

    def tips(tab, el):  # a tooltip is its own element, aimed at the button
        return [t.text for t in tab._list_box.descendants()
                if isinstance(t, ui.tooltip) and t.props.get('target') == '#%s' % el.html_id]

    async def _run():
        lib = FakeLibrary()
        now = time.time()
        lib._held = [held_entry(1, held_at=now - 100, size=100 * 1024 ** 2, emptiable=True, state='held'),
                     held_entry(2, held_at=now - 200, size=300 * 1024 ** 2, emptiable=False, state='moving',
                                problem='The move into the holding folder did not finish.'),
                     held_entry(3, held_at=now - 300, size=50 * 1024 ** 2, emptiable=False, state='orphan',
                                problem='No journal.')]
        async with user_simulation() as user:
            h = await _page(user, lib)
            tab = h['page'].holding_tab
            await tab.refresh_async()
            empties, restores = row_buttons(tab, 'Empty'), row_buttons(tab, 'Restore')
            assert len(empties) == 3 and len(restores) == 3
            assert [b.enabled for b in empties] == [True, False, False]
            assert [b.enabled for b in restores] == [True, True, False]  # Restore stays on for the moving entry
            assert tips(tab, empties[1]) == ['The move into holding did not finish: use Restore.']
            assert tips(tab, empties[2]) == ['No journal.']
            assert tab._free_label.text == 'Emptying all would free 100.0 MB of all held files'
            h['client'].__exit__(None, None, None)

    asyncio.run(_run())
