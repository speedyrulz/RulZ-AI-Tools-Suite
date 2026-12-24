import json

import pytest

from rulz_optimizer import jsonstore


def make(tmp_path):
    return jsonstore.Store(lambda: tmp_path / 'sub' / 'things.json', lambda v: v if isinstance(v, dict) else None)


def test_change_and_load(tmp_path):
    store = make(tmp_path)
    assert store.load() == {}
    store.change(lambda d: d.update(a={'x': 1}))
    assert store.load() == {'a': {'x': 1}} and not list((tmp_path / 'sub').glob('*.tmp'))
    stamp = store.path().stat().st_mtime_ns
    store.change(lambda d: None)  # nothing changed: not written
    assert store.path().stat().st_mtime_ns == stamp


def test_odd_entries_are_left_out_and_a_damaged_file_is_kept(tmp_path):
    store = make(tmp_path)
    store.path().parent.mkdir()
    store.path().write_text(json.dumps({'a': {}, 'b': 3}), encoding='utf-8')
    assert store.load() == {'a': {}}
    store.path().write_text('{broken', encoding='utf-8')
    assert store.load() == {}
    store.change(lambda d: d.update(c={}))
    [aside] = store.path().parent.glob('things.unreadable-*.json')
    assert aside.read_text(encoding='utf-8') == '{broken' and store.load() == {'c': {}}


def test_a_locked_file_is_not_written_over(tmp_path, monkeypatch):
    store = make(tmp_path)
    store.change(lambda d: d.update(a={}))
    monkeypatch.setattr(jsonstore.time, 'sleep', lambda s: None)

    def locked(*a, **k):
        raise PermissionError('in use')
    with monkeypatch.context() as m:
        m.setattr(type(store.path()), 'read_text', locked)
        with pytest.raises(jsonstore.StoreUnreadable):
            store.change(lambda d: d.clear())
    assert store.load() == {'a': {}}


def test_a_file_nested_without_end_counts_as_damaged(tmp_path):
    path = tmp_path / 'x.json'
    path.write_text('{"a": ' + '[' * 200_000, encoding='utf-8')
    store = jsonstore.Store(lambda: path, lambda e: e)
    assert jsonstore.read(path, store._parse) == {}
    assert jsonstore.read_for_write(path, store._parse) == {}
    assert not path.exists() and list(tmp_path.glob('x.unreadable-*.json'))
