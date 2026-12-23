"""0.13.6: less memory held for the same answers: digests instead of JSON texts, shared metadata strings, rows read one
at a time, the old records dropped before the new ones, light action history and CSV written as bytes."""
import codecs
import gc
import json
import sys
import tracemalloc
import weakref

import pytest

from rulz_model_library import civitai, hashing, updates
from rulz_model_library.config import Root, Settings
from rulz_model_library.index import LIGHT_COLUMNS, Index
from rulz_model_library.service import ACTIONS_LOG, Library


def _rec(i: int, **kw) -> dict:
    name = 'f%03d.safetensors' % i
    path = 'C:\\m\\' + name
    return dict({'key': 'win:' + path, 'side': 'win', 'path': path, 'name': name, 'folder': 'C:\\m', 'root_id': 'r1',
                 'root_label': 'Models', 'rel': name, 'size': 100 + i % 4, 'mtime': 1.5, 'format': 'safetensors',
                 'kind': 'lora', 'meta': {'base_model_name': 'sdxl_base', 'n%d' % i: 'x' * 40}, 'sig': 's%d' % (i % 3)},
                **kw)


def _fill(ix, n=12):
    ix.upsert_files([_rec(i) for i in range(n)], 1)
    for i in range(n // 2):
        ix.set_hash('win', _rec(i)['path'], '%064x' % (i % 3), 100 + i % 4, 1.5)
    ix.set_hash_error('win', _rec(n - 1)['path'], 'bad')


@pytest.fixture
def ix(tmp_path):
    made = Index(tmp_path / 'i.sqlite')
    _fill(made)
    yield made
    made.close()


@pytest.fixture
def lib(tmp_path):
    root = tmp_path / 'models'
    root.mkdir()
    settings = Settings(roots=[Root(id='r1', label='Models', side='win', path=str(root), kind='custom', enabled=True,
                                    detected=False)], hash_auto=False, civitai_auto=False, holding_days=0)
    made = Library(settings, data_dir=tmp_path / 'data')
    assert made._ready.wait(10)
    yield made
    made.close()


# ---- index

def test_all_files_holds_no_json_text_and_answers_the_same(ix):
    conn = ix._conn()
    conn.execute('UPDATE files SET meta=CAST(? AS BLOB) WHERE key=?', ('{"a": "b"}', _rec(1)['key']))  # a foreign BLOB
    conn.commit()
    plain = [ix._row(r) for r in conn.execute('SELECT * FROM files')]
    assert ix.all_files() == plain and ix.all_files() == plain
    texts = [k for k in ix._parsed if isinstance(k, str)]
    assert ix._parsed and not texts  # digests only
    assert all(len(k) == 32 for k in ix._parsed if isinstance(k, bytes))


def test_new_metadata_shares_its_strings_between_rows(ix):
    rows = ix.all_files()
    plain = [ix._row(r) for r in ix._conn().execute('SELECT * FROM files')]
    assert rows == plain and [list(r['meta']) for r in rows] == [list(r['meta']) for r in plain]
    a, b = rows[0]['meta'], rows[1]['meta']
    assert next(iter(a)) is next(iter(b)) and a['base_model_name'] is b['base_model_name']


def test_light_rows_one_at_a_time_and_the_queue_rows(ix):
    assert list(ix.iter_light_rows()) == ix.light_rows() == [{c: r[c] for c in LIGHT_COLUMNS} for r in ix.all_files()]
    full = ix.unhashed_files()
    light = ix.unhashed_for_queue()
    assert full and [{k: r[k] for k in light[0]} for r in full] == [dict(r, is_link=bool(r['is_link'])) for r in light]
    assert all('meta' not in r for r in light)


@pytest.mark.parametrize('keys', [None, 'all'])
def test_the_hash_queue_keeps_only_the_fields_it_uses(ix, monkeypatch, keys):
    want = {r['key'] for r in (ix.unhashed_files() if keys is None else ix.all_files())}
    if keys is not None:
        keys = sorted(want)
    monkeypatch.setattr(ix, 'unhashed_files', lambda: pytest.fail('whole rows were read'))
    held = []

    class Lock:  # start() takes the lock once its rows are ready: look at what it holds then
        def __enter__(self):
            held.extend(sys._getframe(1).f_locals['rows'])

        def __exit__(self, *a):
            return False

    q = hashing.HashQueue(ix, lambda: '')
    q._worker = object()
    q._lock = Lock()
    assert q.start(keys) == len(want)
    assert set(q._pending) == want and held and all('meta' not in r for r in held)


# ---- service

def test_jobs_over_every_file_read_the_rows_one_at_a_time(lib, monkeypatch):
    _fill(lib._index)
    lib._index.upsert_files([_rec(20, key='win:p', path='C:\\m\\p.ckpt', name='p.ckpt')], 1)
    want = [r['key'] for r in lib._index.light_rows()]
    monkeypatch.setattr(lib._index, 'light_rows', lambda: pytest.fail('every row was held at once'))
    assert [r['key'] for r in lib._pickle_candidates(set())] == ['win:p']
    lib._index.set_runs({want[0]: {'run_id': 'gone'}})
    lib._relink()
    assert lib._index.get(want[0])['run'] is None  # no runs here: the stored link is removed as before


def test_old_records_and_read_rows_are_let_go_while_new_ones_are_made(lib, monkeypatch):
    ix = lib._index
    _fill(ix)
    before = lib._assemble()[0]
    lib.duplicates()
    lib._real_cache = (before, {})

    class Row(dict):  # a dict that can be watched
        pass

    refs, alive, real_all, real_pickle = [], [], ix.all_files, lib._pickle_record

    def all_files():
        assert lib._cache is None and lib._dup_cache is None and lib._real_cache is None
        rows = [Row(r) for r in real_all()]
        refs.extend(weakref.ref(r) for r in rows)
        return rows

    def pickle_record(row, stored):
        gc.collect()
        alive.append(sum(1 for w in refs if w() is not None))
        return real_pickle(row, stored)

    monkeypatch.setattr(ix, 'all_files', all_files)
    monkeypatch.setattr(lib, '_pickle_record', pickle_record)
    ix._bump()
    after = lib._assemble()[0]
    assert after == before and after is not before
    assert alive == list(range(len(before), 0, -1))


@pytest.mark.parametrize('n', [0, 6])
def test_long_workers_do_not_hold_the_records(lib, monkeypatch, n):
    if n:
        _fill(lib._index, n)
    seen = []

    def check(worker):
        f = sys._getframe(1)
        while f.f_code.co_name != worker:
            f = f.f_back
        _sig, records, by_key = lib._cache
        held = [records, by_key, *records]
        assert not [k for k, v in f.f_locals.items() if any(v is h for h in held)], worker
        seen.append(worker)

    monkeypatch.setattr(civitai, 'lookup', lambda sha, index, **kw: check('_civitai_worker') or {})
    monkeypatch.setattr(updates, 'run', lambda *a, **k: check('_updates_worker'))
    lib._civ.update(running=True, done=0, total=0, errors=0, stopped='')
    lib._civitai_worker()
    assert lib.civitai_status()['total'] == lib.civitai_status()['done'] == (3 if n else 0)
    lib._settings.civitai_updates = True
    lib._upd.update(running=True, done=0, total=0, errors=0, stopped='')
    lib._updates_worker()
    assert not lib._upd['stopped'] and seen.count('_updates_worker') == 1


def test_action_history_makes_only_the_rows_it_returns(lib, monkeypatch):
    lines = []
    for i in range(60):
        aid = 'a%d' % i
        lines.append({'time': i // 3, 'event': 'start', 'action': aid, 'op': 'delete', 'paths': ['/m/%d' % i]})
        if i % 5:
            lines.append({'time': i, 'event': 'end', 'action': aid, 'ok': i % 2 == 0, 'message': 'm%d' % i})
        if i % 7 == 0:
            lines.append({'time': i // 3, 'event': 'auto-empty', 'id': 'e%d' % i, 'ok': True})
    lines.append({'time': 99, 'event': 'start', 'action': 'bad', 'op': 'empty', 'entries': [{'names': 5}]})
    lines.append({'time': 98, 'event': 'start', 'action': 'ok-check', 'op': 'batch-check'})
    lines.append({'time': 98, 'event': 'end', 'action': 'ok-check', 'ok': True})
    (lib._dir / ACTIONS_LOG).write_text('junk\n[1]\n' + ''.join(json.dumps(x) + '\n' for x in lines))
    every = lib.action_history()
    assert len(every) == 60 + 9 and every[0]['name'] == '59' and [r['time'] for r in every] == sorted(
        (r['time'] for r in every), reverse=True)
    # equal times: actions before the automatic emptying, the later one first
    assert [r['name'] for r in every if r['time'] == 7] == ['23', '22', '21', 'e21']
    made = []
    real = Library._history_row.__func__
    monkeypatch.setattr(Library, '_history_row', classmethod(lambda cls, *a: made.append(1) or real(cls, *a)))
    assert lib.action_history(limit=4) == every[:4]
    assert len(made) == 5  # the four returned and the one that cannot be shown


def _records(n):
    return [{'name': '=m%d' % i, 'kind': 'lora', 'size': i, 'mtime': 1.5, 'note': 'é中 "q"\r\n' + 'n' * 2000,
             'tags': ['a', 'b'], 'used_by': [1]} for i in range(n)]


def test_csv_bytes_are_the_same_and_the_text_is_not_held_three_times():
    records = _records(1000)
    tracemalloc.start()
    try:
        data = Library.records_csv(records)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert data.startswith(codecs.BOM_UTF8 + b'"') and data.count(b'\r\n"\'=m') == 1000
    assert data[3:].decode('utf-8').encode('utf-8') == data[3:]
    assert peak < 2.5 * len(data), (peak, len(data))


def test_csv_lone_surrogate_fails_as_before():
    records = _records(3)
    records[1]['name'] = 'a\udcff'
    with pytest.raises(UnicodeEncodeError) as got:
        Library.records_csv(records)
    records[1]['name'] = 'a?'
    text = Library.records_csv(records)[3:].decode('utf-8')
    with pytest.raises(UnicodeEncodeError) as want:
        text.replace('a?', 'a\udcff').encode('utf-8')
    assert str(got.value) == str(want.value)
