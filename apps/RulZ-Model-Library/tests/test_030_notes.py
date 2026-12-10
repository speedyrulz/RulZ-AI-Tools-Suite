import json
import threading

import pytest

from rulz_model_library import notes
from rulz_model_library.notes import NotesStore

A = 'a' * 64
B = 'b' * 64


def test_missing_file_is_empty_and_writable(tmp_path):
    s = NotesStore(tmp_path)
    st = s.status()
    assert st['state'] == 'missing' and not st['read_only'] and not st['backup_ok']
    assert s.get(A) == {'note': '', 'tags': [], 'favourite': False, 'updated_at': 0.0}
    assert s.items() == {} and s.all_tags() == [] and s.favourites() == set()
    assert not (tmp_path / 'notes.json').exists()


def test_set_get_roundtrip_and_reload(tmp_path):
    s = NotesStore(tmp_path)
    e = s.set(A.upper(), note='  good one  ', tags=['Zed', 'alpha'], favourite=True)
    assert e['note'] == 'good one' and e['tags'] == ['alpha', 'Zed'] and e['favourite'] is True
    assert e['updated_at'] > 0
    again = NotesStore(tmp_path)
    assert again.get(A) == e and again.status()['state'] == 'ok'
    assert again.favourites() == {A}
    data = json.loads((tmp_path / 'notes.json').read_text('utf-8'))
    assert data['version'] == 1 and set(data['items']) == {A}


def test_only_given_fields_change(tmp_path):
    s = NotesStore(tmp_path)
    s.set(A, note='n', tags=['x'], favourite=True)
    s.set(A, note='m')
    assert s.get(A)['tags'] == ['x'] and s.get(A)['favourite'] is True and s.get(A)['note'] == 'm'
    s.set(A, favourite=False)
    assert s.get(A)['note'] == 'm'
    s.set(A, tags=[])
    assert s.get(A)['tags'] == []


def test_empty_entry_is_removed(tmp_path):
    s = NotesStore(tmp_path)
    s.set(A, note='n')
    s.set(A, note='')
    assert A not in s.items()
    assert json.loads((tmp_path / 'notes.json').read_text('utf-8'))['items'] == {}


def test_tags_rules(tmp_path):
    s = NotesStore(tmp_path)
    s.set(A, tags=['  Style ', 'style', 'STYLE', 'b  c', ''])
    assert s.get(A)['tags'] == ['b c', 'Style']
    with pytest.raises(ValueError, match='40'):
        s.set(A, tags=['x' * 41])
    s.set(A, tags=['x' * 40])
    with pytest.raises(ValueError, match='20'):
        s.set(A, tags=['t%d' % i for i in range(21)])
    s.set(A, tags=['t%d' % i for i in range(20)])
    with pytest.raises(ValueError):
        s.set(A, tags='notalist')
    with pytest.raises(ValueError):
        s.set(A, tags=[1])
    assert len(s.get(A)['tags']) == 20  # a refused change left it as it was


def test_note_limit_and_bad_input(tmp_path):
    s = NotesStore(tmp_path)
    s.set(A, note='x' * 4000)
    with pytest.raises(ValueError, match='4000'):
        s.set(A, note='x' * 4001)
    with pytest.raises(ValueError):
        s.set('nothex', note='n')
    with pytest.raises(ValueError):
        s.set(None, note='n')
    with pytest.raises(ValueError):
        s.set(B, favourite='yes')
    assert s.get('nothex')['note'] == ''  # get is lenient


def test_all_tags_and_favourites_across_files(tmp_path):
    s = NotesStore(tmp_path)
    s.set(A, tags=['Beta', 'alpha'], favourite=True)
    s.set(B, tags=['beta', 'gamma'])
    assert s.all_tags() == ['alpha', 'Beta', 'gamma'] or s.all_tags() == ['alpha', 'beta', 'gamma']
    assert len(s.all_tags()) == 3
    assert s.favourites() == {A}


def test_backup_keeps_previous_content(tmp_path):
    s = NotesStore(tmp_path)
    s.set(A, note='one')
    assert not (tmp_path / 'notes.json.bak').exists()  # nothing before the first write
    s.set(A, note='two')
    bak = json.loads((tmp_path / 'notes.json.bak').read_text('utf-8'))
    assert bak['items'][A]['note'] == 'one'
    assert s.status()['backup_ok']


def test_damaged_file_is_read_only_and_untouched(tmp_path):
    p = tmp_path / 'notes.json'
    p.write_text('{this is not json', encoding='utf-8')
    s = NotesStore(tmp_path)
    st = s.status()
    assert st['state'] == 'damaged' and st['read_only'] and st['detail']
    with pytest.raises(ValueError, match='read-only'):
        s.set(A, note='n')
    assert p.read_text(encoding='utf-8') == '{this is not json'
    assert sorted(x.name for x in tmp_path.iterdir()) == ['notes.json']
    with pytest.raises(ValueError):
        s.restore_backup()  # no backup


@pytest.mark.parametrize('content', [
    '[]', '{"version": 1}', '{"version": 1, "items": []}', '{"items": {}}',
    '{"version": 2, "items": {}}',
    json.dumps({'version': 1, 'items': {'short': {}}}),
    json.dumps({'version': 1, 'items': {'a' * 64: {'note': 5}}}),
    json.dumps({'version': 1, 'items': {'a' * 64: {'tags': 'x'}}}),
])
def test_wrong_shapes_are_damaged(tmp_path, content):
    (tmp_path / 'notes.json').write_text(content, encoding='utf-8')
    assert NotesStore(tmp_path).status()['state'] == 'damaged'


@pytest.mark.parametrize('entry', [
    {}, {'tags': [], 'favourite': True, 'updated_at': 1.0},  # no note
    {'note': 'x', 'favourite': True, 'updated_at': 1.0},  # no tags
    {'note': 'x', 'tags': [], 'updated_at': 1.0},  # no favourite
    {'note': 'x', 'tags': [], 'favourite': True},  # no updated_at
    {'note': 'x', 'tags': [], 'favourite': True, 'updated_at': 1.0, 'extra': 1},
])
def test_incomplete_entries_make_the_file_damaged_and_untouched(tmp_path, entry):
    p = tmp_path / 'notes.json'
    text = json.dumps({'version': 1, 'items': {A: entry}})
    p.write_text(text, encoding='utf-8')
    s = NotesStore(tmp_path)
    assert s.status()['state'] == 'damaged' and s.status()['read_only']
    with pytest.raises(ValueError, match='read-only'):
        s.set(A, note='n')
    assert p.read_text(encoding='utf-8') == text


def test_backup_failure_refuses_the_save(tmp_path, monkeypatch):
    s = NotesStore(tmp_path)
    s.set(A, note='one')
    real = notes.config._write_atomic

    def no_backup(path, raw):
        if str(path).endswith('.bak'):
            raise PermissionError(13, 'backup says no')
        return real(path, raw)

    with monkeypatch.context() as m:
        m.setattr(notes.config, '_write_atomic', no_backup)
        with pytest.raises(ValueError, match='backup could not be written'):
            s.set(A, note='two')
    assert s.get(A)['note'] == 'one'
    assert NotesStore(tmp_path).get(A)['note'] == 'one'


def test_first_save_needs_no_backup(tmp_path, monkeypatch):
    s = NotesStore(tmp_path)
    real = notes.config._write_atomic

    def no_backup(path, raw):
        if str(path).endswith('.bak'):
            raise PermissionError(13, 'backup says no')
        return real(path, raw)

    monkeypatch.setattr(notes.config, '_write_atomic', no_backup)
    s.set(A, note='one')
    assert NotesStore(tmp_path).get(A)['note'] == 'one'


def test_restore_backup_keeps_broken_file(tmp_path):
    s = NotesStore(tmp_path)
    s.set(A, note='one')
    s.set(A, note='two')  # .bak = one
    (tmp_path / 'notes.json').write_text('garbage', encoding='utf-8')
    s2 = NotesStore(tmp_path)
    st = s2.status()
    assert st['state'] == 'damaged' and st['backup_ok'] and st['read_only']
    s2.restore_backup()
    assert s2.status()['state'] == 'ok' and not s2.status()['read_only']
    assert s2.get(A)['note'] == 'one'
    broken = [x for x in tmp_path.iterdir() if x.name.startswith('notes.json.broken-')]
    assert len(broken) == 1 and broken[0].read_text(encoding='utf-8') == 'garbage'
    s2.set(A, note='three')
    assert NotesStore(tmp_path).get(A)['note'] == 'three'


def test_damaged_backup_is_not_offered(tmp_path):
    (tmp_path / 'notes.json').write_text('garbage', encoding='utf-8')
    (tmp_path / 'notes.json.bak').write_text('also garbage', encoding='utf-8')
    s = NotesStore(tmp_path)
    assert not s.status()['backup_ok']
    with pytest.raises(ValueError, match='backup'):
        s.restore_backup()
    assert (tmp_path / 'notes.json').read_text(encoding='utf-8') == 'garbage'


def test_restore_refused_when_not_damaged(tmp_path):
    s = NotesStore(tmp_path)
    s.set(A, note='n')
    with pytest.raises(ValueError):
        s.restore_backup()


def test_unreadable_file_is_read_only_not_overwritten(tmp_path, monkeypatch):
    p = tmp_path / 'notes.json'
    p.write_text(json.dumps({'version': 1, 'items': {}}), encoding='utf-8')
    monkeypatch.setattr(notes, 'READ_DELAY', 0)
    real = type(p).read_bytes

    def locked(self):
        if self.name == 'notes.json':
            raise PermissionError(13, 'held by another program')
        return real(self)

    with monkeypatch.context() as m:
        m.setattr(type(p), 'read_bytes', locked)
        s = NotesStore(tmp_path)
    st = s.status()
    assert st['state'] == 'unreadable' and st['read_only']
    with pytest.raises(ValueError, match='read-only'):
        s.set(A, note='n')
    with pytest.raises(ValueError):
        s.restore_backup()  # only a damaged file is restorable
    assert json.loads(p.read_text('utf-8')) == {'version': 1, 'items': {}}


def test_write_failure_changes_nothing(tmp_path, monkeypatch):
    s = NotesStore(tmp_path)
    s.set(A, note='one')

    def boom(path, raw):
        raise PermissionError(13, 'disk says no')

    with monkeypatch.context() as m:
        m.setattr(notes.config, '_write_atomic', boom)
        with pytest.raises(ValueError, match='could not be saved'):
            s.set(A, note='two')
    assert s.get(A)['note'] == 'one'
    assert NotesStore(tmp_path).get(A)['note'] == 'one'


def test_threads_do_not_lose_updates(tmp_path):
    s = NotesStore(tmp_path)
    shas = ['%064x' % i for i in range(1, 9)]

    def work(sha):
        for n in range(5):
            s.set(sha, note='n%d' % n)

    ts = [threading.Thread(target=work, args=(x,)) for x in shas]
    [t.start() for t in ts]
    [t.join() for t in ts]
    again = NotesStore(tmp_path)
    assert all(again.get(x)['note'] == 'n4' for x in shas)


def test_returned_dicts_are_copies(tmp_path):
    s = NotesStore(tmp_path)
    s.set(A, tags=['x'])
    s.get(A)['tags'].append('y')
    s.items()[A]['tags'].append('z')
    assert s.get(A)['tags'] == ['x']
