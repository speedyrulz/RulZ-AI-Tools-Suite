"""0.13.3: work that was done for nothing. Counts, not times: how often something is read, written or drawn."""
from __future__ import annotations

import asyncio
import os
import random
import threading
import time
from pathlib import Path

import pytest
from nicegui.testing import user_simulation

from rulz_model_library import batch, fsops, hashing, headers, inbox, picklescan, previews, runs, scan
from rulz_model_library.config import Root, Settings
from rulz_model_library.service import Library
from rulz_model_library.ui import app_page
from test_ui_actions import _page

SHA = 'ab' * 32


def _root(path) -> Root:
    return Root(id='r1', label='Models', side='win', path=str(path), kind='custom', enabled=True, detected=False)


@pytest.fixture
def lib(tmp_path):
    root = tmp_path / 'models'
    root.mkdir()
    made = Library(Settings(roots=[_root(root)], hash_auto=False, civitai_auto=False, holding_days=0),
                   data_dir=tmp_path / 'data')
    yield made
    made.close()


def _scan(lib) -> None:
    lib.rescan()
    end = time.time() + 30
    while time.time() < end:
        t = lib._scan_thread
        if t is None or not t.is_alive():
            return
        time.sleep(0.01)
    raise AssertionError('the scan did not end')


def _rec(n: int, folder: str = 'C:\\m', **kw) -> dict:
    name = 'f%05d.safetensors' % n
    path = folder + '\\' + name
    return dict({'key': 'win:' + path, 'side': 'win', 'path': path, 'name': name, 'folder': folder, 'root_id': 'r1',
                 'root_label': 'Models', 'rel': name, 'size': 100 + n, 'mtime': 1.5, 'format': 'safetensors',
                 'kind': 'lora', 'meta': {'a': 1}, 'sig': 's%d' % n}, **kw)


# ---- index

def test_an_unchanged_rescan_keeps_the_revision_and_every_row(lib, tmp_path, make_st):
    for i in range(120):
        make_st(tmp_path / 'models' / ('m%03d.safetensors' % i), {'w': ('F32', [2 + i])}, {'n': str(i)})
    _scan(lib)
    records, _ = lib._assemble()
    assert len(records) == 120
    revision, seen = lib._index.revision, lib.view_version()
    _scan(lib)
    assert lib._index.revision == revision
    assert lib._assemble()[0] is records  # not rebuilt
    assert lib.view_version() != seen  # a page still looks once (a new preview is not in the index)
    os.unlink(tmp_path / 'models' / 'm007.safetensors')
    make_st(tmp_path / 'models' / 'm008.safetensors', {'w': ('F32', [9, 9])}, {'n': 'new'})
    _scan(lib)
    after = {r['name']: r for r in lib._assemble()[0]}
    assert len(after) == 119 and 'm007.safetensors' not in after
    assert after['m008.safetensors']['meta'] != {r['name']: r for r in records}['m008.safetensors']['meta']


def test_upsert_bumps_for_any_changed_column(lib):
    ix = lib._index
    ix.upsert_files([_rec(1)], 1)
    for change in ({'mtime': 2.5}, {'root_label': 'x'}, {'meta': {'a': 2}}, {'size': 7}, {'header_ok': False},
                   {'hf': {'repo': 'a', 'file': 'b'}}):
        before = ix.revision
        ix.upsert_files([_rec(1, **change)], 2)
        assert ix.revision == before + 1, change
        ix.upsert_files([_rec(1)], 2)
    before = ix.revision
    assert ix.upsert_file(_rec(1), 9) is False and ix.revision == before
    assert ix.finish_root('r1', 9) == 0 and ix.revision == before  # seen by scan 9, nothing dropped
    assert ix.finish_root('r1', 10) == 1 and ix.revision == before + 1


def test_the_same_civitai_version_list_again_does_not_reset_the_view(lib):
    ix = lib._index
    ix.put_update(5, {'versions': [{'id': 1}], 'checked_at': 1.0}, 1.0)
    before = ix.revision
    ix.put_update(5, {'versions': [{'id': 1}], 'checked_at': 2.0}, 2.0)
    assert ix.revision == before and ix.get_update(5)['checked_at'] == 2.0
    ix.put_update(5, {'versions': [{'id': 2}]}, 3.0)
    assert ix.revision == before + 1


def test_unhashed_files_and_get_pickle_answer_like_the_full_reads(lib):
    ix = lib._index
    ix.upsert_files([_rec(i) for i in range(12)], 1)
    for i in range(6):
        ix.set_hash('win', _rec(i)['path'], '%064x' % i, 100 + i, 1.5)
    ix.set_hash_error('win', _rec(7)['path'], 'bad')
    ix.upsert_files([_rec(2, size=1)], 2)  # its hash is stale now
    want = [r for r in ix.all_files() if not r['sha256'] or r['hash_state'] in ('stale', 'error')]
    assert ix.unhashed_files() == want and len(want) == 7
    ix.put_pickle('k', 1, 2.0, 'ok', {'format': 'pickle'}, rules='r')
    assert ix.get_pickle('k') == ix.pickle_map()['k'] and ix.get_pickle('other') is None


# ---- the hash queue

class RowIndex:
    def __init__(self, rows) -> None:
        self.rows = {r['key']: r for r in rows}

    def get(self, key):
        return self.rows.get(key)

    def release_thread(self) -> None:
        pass


def _row(key: str, size: int) -> dict:
    return {'key': key, 'side': 'win', 'real_path': 'C:\\' + key, 'path': 'C:\\' + key, 'name': key, 'size': size,
            'mtime': 1.0, 'sha256': None, 'hash_state': 'none', 'root_id': 'r1'}


def test_queue_order_is_smallest_first_then_first_queued_and_release_leaves_nothing(monkeypatch):
    rng = random.Random(3)
    rows = [_row('k%03d' % i, rng.choice([1, 2, 2, 3, 50])) for i in range(200)]
    q = hashing.HashQueue(RowIndex(rows), lambda: '')
    done: list = []
    monkeypatch.setattr(q, '_hash_one', lambda row, distro=None: done.append(row['key']))
    q._worker = object()  # queued without a worker first
    q.start([r['key'] for r in rows])
    gone = {r['key'] for r in rows[::7]}
    for r in rows[::7]:
        assert q.release('win', r['real_path'])
    assert set(q._rows_real) == set(q._pending) == set(q._pending_real.values()) == {r['key'] for r in rows} - gone
    for r in rows[::7]:
        q.unblock('win', r['real_path'])
    q.start(['k000'])  # released and queued again: once in the result
    q._worker = None
    q.start([])
    assert q.wait_idle(20)
    left = [r for r in rows if r['key'] not in gone or r['key'] == 'k000']
    assert sorted(done) == sorted(r['key'] for r in left)
    sizes = {r['key']: r['size'] for r in rows}
    assert [sizes[k] for k in done] == sorted(sizes[k] for k in done)
    for size in set(sizes.values()):
        same = [k for k in done if sizes[k] == size]
        assert same == sorted(same, key=lambda k: (k == 'k000', k))  # queued again: behind its equals
    assert not q._heap and not q._rows_real


def test_start_verify_keeps_order_and_moves_a_queued_file_to_the_front():
    q = hashing.HashQueue(RowIndex([]), lambda: '')
    q._worker = object()
    job = lambda n: {'key': n, 'side': 'win', 'real_path': n, 'size': 1}  # noqa: E731
    assert q.start_verify([job('a'), job('b'), job('a'), job('c'), job('d')]) == 4
    assert q.start_verify([job('c'), job('x')], front=True) == 1
    assert [j['key'] for j in q._vpending] == ['c', 'x', 'a', 'b', 'd']


# ---- service

def test_copies_differ_is_the_pair_rule(lib):
    rng = random.Random(1)

    def parent(m):
        return m['rel'].replace('\\', '/').rsplit('/', 1)[0].rsplit('/', 1)[-1].lower() if '/' in m['rel'] else ''

    roots = [_root('C:\\a'), Root(id='r2', label='B', side='win', path='C:\\b', kind='custom', enabled=True,
                                  detected=False)]
    lib._settings.roots = roots
    recs = []
    for g in range(60):
        for i in range(rng.randint(1, 6)):
            root, sub = rng.choice(('r1', 'r2')), rng.choice(('x', 'y', 'X', 'p/x', ''))
            name = 'g%d.safetensors' % g
            folder = 'C:\\%s\\%d\\%s' % (root, i, sub)
            recs.append(_rec(0, path=folder + '\\' + name, key='win:%s\\%s' % (folder, name), name=name, folder=folder,
                             root_id=root, rel=(sub + '/' if sub else '') + name, sig='s', size=5))
    lib._index.upsert_files(recs, 1)
    shas = {}
    for r in recs:
        shas[r['key']] = '%064x' % rng.randint(1, 3)
        lib._index.set_hash('win', r['path'], shas[r['key']], 5, 1.5)
    want = set()
    for a in recs:
        for b in recs:
            if a['name'] == b['name'] and shas[a['key']] != shas[b['key']] \
                    and (a['root_id'] != b['root_id'] or parent(a) == parent(b)):
                want.add(a['key'])
    records = lib._assemble()[0]
    assert len(records) == len(recs)
    assert {r['key'] for r in records if 'copies differ' in r['flags']} == want and want


def test_duplicates_are_grouped_once_and_handed_out_as_copies(lib):
    recs = [_rec(i, folder='C:\\m\\%d' % i, size=100) for i in range(4)]
    lib._index.upsert_files(recs, 1)
    for r in recs[:3]:
        lib._index.set_hash('win', r['path'], SHA, 100, 1.5)
    assert lib.totals()['duplicate_bytes'] == 200
    groups = lib._dup_groups()
    got = lib.duplicates()
    assert got == groups and lib._dup_groups() is groups
    got[0]['files'][0]['name'] = 'edited'
    got[0]['count'] = 0
    assert lib.duplicates()[0]['files'][0]['name'] != 'edited' and lib.duplicates()[0]['count'] == 3
    lib._index.set_hash('win', recs[3]['path'], SHA, 100, 1.5)
    assert lib.duplicates()[0]['count'] == 4 and lib.totals()['duplicate_bytes'] == 300


def test_a_batch_does_not_build_the_library_view_for_each_file(lib, tmp_path, make_st, monkeypatch):
    root = tmp_path / 'models'
    for i in range(6):
        make_st(root / ('d%d.safetensors' % i), {'w': ('F32', [2 + i])}, {'n': str(i)})
    _scan(lib)
    keys = [r['key'] for r in lib.files()]
    plan = lib.plan_batch(keys)
    assert plan['fingerprint'] and all(i['warnings'] for i in plan['items'])  # the dialog still has its texts
    builds, pickles = [], []
    real, real_map = lib._index.civitai_map, lib._index.pickle_map
    monkeypatch.setattr(lib._index, 'civitai_map', lambda: (builds.append(1), real())[1])
    monkeypatch.setattr(lib._index, 'pickle_map', lambda: (pickles.append(1), real_map())[1])
    lib.delete_many(keys, fingerprint=plan['fingerprint'])
    end = time.time() + 30
    while lib.action_status()['running'] and time.time() < end:
        time.sleep(0.02)
    last = lib.action_status()['last']
    assert last['ok'], last
    assert len(lib.held()) == 6
    assert len(builds) <= 2, 'the view was rebuilt %d times for 6 files' % len(builds)


def test_clearing_the_preview_queue_forgets_the_generations(lib):
    lib._pv_queue[SHA] = 'u'
    lib._pv_gens[SHA] = 0
    lib.remove_downloaded_previews()
    assert not lib._pv_queue and not lib._pv_gens


# ---- files

def test_side_files_from_a_listing_are_the_same(tmp_path):
    for n in ('a.safetensors', 'a.png', 'a.preview.png', 'a.json', 'b.safetensors', 'b.gguf', 'b.png', 'ab.png'):
        (tmp_path / n).write_bytes(b'1')
    listed = fsops.folder_entries(str(tmp_path))
    for n in ('a.safetensors', 'b.safetensors', 'b.gguf', 'gone.gguf'):
        p = str(tmp_path / n)
        assert fsops.side_files(p, listed) == fsops.side_files(p)
    with pytest.raises(fsops.OpError):
        fsops.folder_entries(str(tmp_path / 'missing'))


def test_local_candidates_from_a_listing_are_the_same(tmp_path):
    for n in ('a.safetensors', 'a.png', 'a.preview.png', 'b.jpg'):
        (tmp_path / n).write_bytes(b'\x89PNG\r\n\x1a\n')
    names = previews.folder_names(tmp_path)
    for n in ('a.safetensors', 'b.safetensors', 'c.safetensors'):
        assert previews.local_candidates(tmp_path / n, names) == previews.local_candidates(tmp_path / n)
    assert previews.local_candidates(tmp_path / 'a.safetensors')
    assert previews.folder_names(tmp_path / 'missing') == {}


def test_the_inbox_scan_reads_a_safetensors_header_once_and_still_refuses_a_cut_one(tmp_path, make_st, monkeypatch):
    good = Path(make_st(tmp_path / 'good.safetensors', {'w': ('F32', [64])}))
    cut = Path(make_st(tmp_path / 'cut.safetensors', {'w': ('F32', [64])}))
    cut.write_bytes(cut.read_bytes()[:-10])
    reads = []
    real = headers.read_safetensors
    monkeypatch.setattr(headers, 'read_safetensors', lambda *a, **k: (reads.append(os.path.basename(str(a[0]))),
                                                                       real(*a, **k))[1])
    only = {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in (good, cut)}
    out: list = []
    assert scan._scan_ready(_root(tmp_path), only, out.append, lambda *a: None, None, None)
    by = {r['name']: r for r in out}
    assert by['good.safetensors']['header_ok'] and not by['cut.safetensors']['header_ok']
    assert reads.count('good.safetensors') == 1


def test_the_inbox_tensor_cache_holds_a_big_inbox(monkeypatch):
    class Lib:
        _inbox_tensor_cache: dict = {}

    reads = []
    monkeypatch.setattr(headers, 'tensor_facts', lambda p, f: (reads.append(p), {'lora': True})[1])
    recs = [{'path': 'p%d' % i, 'size': 1, 'mtime': 1.0, 'format': 'safetensors'} for i in range(250)]
    for _ in range(3):
        for r in recs:
            inbox._tensor_facts(Lib, r)
    assert len(reads) == 250


def test_the_inbox_list_reads_the_folder_once(lib, tmp_path, monkeypatch):
    dl = tmp_path / 'dl'
    dl.mkdir()
    recs = []
    for i in range(5):
        p = dl / ('m%d.gguf' % i)
        p.write_bytes(b'1')
        (dl / ('m%d.png' % i)).write_bytes(b'1')
        recs.append({'key': 'win:%s' % p, 'path': str(p), 'name': p.name, 'size': 1, 'mtime': 1.0, 'format': 'gguf',
                     'kind': 'llm', 'root_id': inbox.ROOT_ID, 'sha256': SHA if i == 0 else None, 'error': '',
                     'hash_state': 'done' if i == 0 else 'none', 'header_ok': True, 'base_model': '', 'civitai': None})
    have = dict(recs[0], key='win:have', path='C:\\have.gguf', root_id='r1', root_label='Models')

    class Ready:
        def is_ready(self, *a):
            return True

    monkeypatch.setattr(lib, '_inbox_root_obj', _root(dl))
    monkeypatch.setattr(lib, '_inbox_poller', Ready())
    monkeypatch.setattr(lib, '_assemble', lambda: (recs + [have, dict(have, sha256='cd' * 32)], {}))
    listings = []
    real = fsops.folder_entries
    monkeypatch.setattr(fsops, 'folder_entries', lambda f: (listings.append(f), real(f))[1])
    out = inbox.inbox_list(lib)
    assert [r['side_files'] for r in out] == [['m%d.png' % i] for i in range(5)]
    assert [len(r['already_have']) for r in out] == [1, 0, 0, 0, 0]
    assert len(listings) == 1
    lib._inbox_root_obj = lib._inbox_poller = None


def test_run_links_take_the_deepest_run_folder():
    made = [{'run_id': n, 'job': n, 'job_dir': d, 'started': 1.0, 'trigger_word': '', 'arch': ''}
            for n, d in (('top', 'C:\\out'), ('deep', 'C:\\out\\job'), ('wsl', '/home/u/out/job'))]
    files = [{'key': k, 'side': s, 'path': p, 'sha256': None, 'mtime': 5.0} for k, s, p in (
        ('1', 'win', 'C:\\out\\job\\sub\\a.st'), ('2', 'win', 'C:\\out\\b.st'), ('3', 'win', 'C:\\out2\\b.st'),
        ('4', 'wsl', '/home/u/out/job/a.st'), ('5', 'wsl', '/home/u/out/jobs/a.st'), ('6', 'win', 'C:\\out\\job'))]
    got = {k: v and v['run_id'] for k, v in runs.link(files, made).items()}
    assert got == {'1': 'deep', '2': 'top', '3': None, '4': 'wsl', '5': None, '6': 'top'}


def test_an_old_checkpoint_with_raw_tensors_is_judged_on_its_first_bytes(tmp_path, monkeypatch):
    import pickle
    p = tmp_path / 'old.pth'
    head = pickle.dumps({'a': 1}, protocol=2) + b'cos\nsystem\n)R.'
    p.write_bytes(head + b'\xff' * (picklescan.PROBE_BYTES * 4))
    seen = []
    real = picklescan._walk_part
    monkeypatch.setattr(picklescan, '_walk_part', lambda data, acc, **k: (seen.append(len(data)), real(data, acc, **k))[1])
    r = picklescan.scan(p)
    assert r['dangerous'] == ['os.system'] and seen == [picklescan.PROBE_BYTES]
    # pickles that go on past the first bytes are followed to the end
    p.write_bytes(pickle.dumps(1, 2) * (picklescan.PROBE_BYTES // 4) + b'cos\nsystem\n)R.')
    monkeypatch.setattr(picklescan, 'MAX_RAW_STREAMS', 10 ** 6)
    assert picklescan.scan(p)['dangerous'] == ['os.system']


# ---- the page

def _dups(lib, n: int = 6) -> None:
    recs = [_rec(i, folder='C:\\m\\%d' % i, size=100) for i in range(n)]
    lib._index.upsert_files(recs, 1)
    for i, r in enumerate(recs):
        lib._index.set_hash('win', r['path'], '%064x' % (i // 2), 100, 1.5)
    lib._index.upsert_files([_rec(99, header_ok=False, error='cut')], 1)


def _ids(tab) -> list:
    return [c.id for c in tab._list_box.descendants()]


def _with_page(lib, check) -> None:
    async def _run() -> None:
        async with user_simulation() as user:
            h = await _page(user, lib)
            try:
                await check(h['page'])
            finally:
                h['client'].__exit__(None, None, None)

    asyncio.run(_run())


def test_hidden_cards_are_drawn_when_their_tab_opens_and_busy_only_toggles_buttons(lib):
    _dups(lib)

    async def check(page) -> None:
        dup, prob = page.duplicates_tab, page.problems_tab
        assert not _ids(dup) and not _ids(prob)
        dup.set_busy(True)
        dup.set_busy(False)
        assert not _ids(dup)
        page._switch_tab('problems')
        assert _ids(prob)
        page._switch_tab('duplicates')
        ids = _ids(dup)
        # 0.20.0: 6 Delete this copy and 3 Keep these on purpose
        assert ids and len(dup._del_btns) == 9 and all(b.enabled and not t.visible for b, t in dup._del_btns)
        dup.set_busy(True)
        assert all(not b.enabled and t.visible for b, t in dup._del_btns) and not dup._keep_btn.enabled
        lib._index._bump()
        dup.refresh()
        dup.set_busy(False)
        assert all(b.enabled and not t.visible for b, t in dup._del_btns) and _ids(dup) == ids
        dup.set_busy(True)
        dup._drawn_sig = None
        dup.refresh()  # cards drawn while busy start disabled
        assert _ids(dup) != ids and all(not b.enabled and t.visible for b, t in dup._del_btns)

    _with_page(lib, check)


def test_the_table_is_sent_only_when_its_rows_differ_and_inspect_draws_once(lib):
    _dups(lib)
    keys = [r['key'] for r in lib.files()]

    async def check(page) -> None:
        tab = page.library_tab
        sent = []
        real = tab._table.update
        tab._table.update = lambda: (sent.append(1), real())[1]
        tab.select_file(keys[0])
        await tab._set_notes(keys[0], note='text')
        tab._close_detail()
        page._switch_tab('duplicates')
        gen = tab._detail_gen
        page._inspect_file(keys[1])
        assert page.tabs.value == 'library' and tab.selected_key == keys[1] and tab._detail_gen == gen + 1
        assert not sent
        tab.search = 'no such file'
        tab.refresh_table(force=False)
        assert sent

    _with_page(lib, check)


def test_slow_redraws_are_spaced_out_while_hashing_and_the_last_one_is_drawn(lib, monkeypatch):
    _dups(lib)
    state = {'running': True}
    monkeypatch.setattr(lib, 'hash_status', lambda: {'running': state['running'], 'paused': False, 'queue': 1})
    monkeypatch.setattr(app_page, 'REDRAW_SLOW', 0.01)
    monkeypatch.setattr(app_page, 'REDRAW_SPACING', 10 ** 6)

    async def check(page) -> None:
        drawn = []
        real = page._refresh_all_data
        page._refresh_all_data = lambda force=True: (drawn.append(1), time.sleep(0.06), real(force))[2]  # a slow redraw, also
        # for the Windows clock (15.6 ms steps)
        lib._index._bump()
        page._redraw_not_before = 0.0
        page.poll_status()
        assert len(drawn) == 1
        for _ in range(5):
            lib._index._bump()
            page.poll_status()
        assert len(drawn) == 1
        state['running'] = False
        page.poll_status()
        assert len(drawn) == 2 and page._last_view_version == lib.view_version()
        lib._index._bump()
        page.poll_status()  # nothing runs: at once
        assert len(drawn) == 3

    _with_page(lib, check)


def test_the_holding_list_is_kept_while_nothing_changed(lib):
    async def check(page) -> None:
        tab = page.holding_tab
        await asyncio.sleep(0.3)
        entry = {'id': 'a', 'entry': 'x', 'size': 5, 'state': 'held', 'files': [{'name': 'a.st', 'orig_path': 'C:\\a.st'}]}
        tab.entries = [entry, dict(entry, id='b', state='damaged', problem='broken')]
        tab.render()
        ids = _ids(tab)
        assert ids and tab._busy_btns
        tab.set_busy(True)
        assert not any(b.enabled for b in tab._busy_btns) and not tab._empty_all_btn.enabled
        tab.render()
        tab.set_busy(False)
        assert all(b.enabled for b in tab._busy_btns) and _ids(tab) == ids
        assert len(tab._busy_btns) == 2  # never the damaged entry's
        tab.entries = [entry]
        tab.render()
        assert _ids(tab) != ids

    _with_page(lib, check)


@pytest.mark.parametrize('name', ['space', 'runs'])
def test_only_one_background_read_at_a_time_and_the_last_change_is_read(lib, monkeypatch, name):
    running, most, calls = [0], [0], []
    changed = threading.Event()  # the first read lasts until every change is in, however slow the PC is
    real = getattr(lib, {'space': 'space', 'runs': 'runs_view'}[name])

    def slow():
        running[0] += 1
        most[0] = max(most[0], running[0])
        calls.append(lib._index.revision)
        changed.wait(30)
        time.sleep(0.05)
        running[0] -= 1
        return real()

    monkeypatch.setattr(lib, {'space': 'space', 'runs': 'runs_view'}[name], slow)

    async def check(page) -> None:
        tab = getattr(page, name + '_tab')
        try:
            tab.refresh(True)
            deadline = time.monotonic() + 30
            while not calls and time.monotonic() < deadline:
                await asyncio.sleep(0.01)
            for _ in range(5):
                await asyncio.sleep(0.02)
                lib._index._bump()
                tab.refresh()
            assert len(calls) == 1  # the changes started no read of their own
        finally:
            changed.set()
        while tab._reading and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert most[0] == 1 and len(calls) == 2 and calls[-1] == lib._index.revision and not tab._reading

    _with_page(lib, check)


def test_the_settings_timers_run_only_while_settings_is_open(lib):
    async def check(page) -> None:
        timers = page.settings_tab._status_timers
        assert len(timers) == 3 and not any(t.active for t in timers)
        page._switch_tab('settings')
        assert all(t.active for t in timers)
        page._switch_tab('library')
        assert not any(t.active for t in timers)

    _with_page(lib, check)


def test_the_runs_view_lists_a_model_folder_once(lib, tmp_path, monkeypatch):
    folder = tmp_path / 'models'
    listed: dict = {}
    calls = []
    real = previews.folder_names
    monkeypatch.setattr(previews, 'folder_names', lambda f: (calls.append(str(f)), real(f))[1])
    for i in range(4):
        (folder / ('a%d.png' % i)).write_bytes(b'\x89PNG\r\n\x1a\n' + b'0' * 64)
        batch._preview_next_to(lib, 'win', str(folder / ('a%d.safetensors' % i)), listed)
    assert len(calls) == 1
