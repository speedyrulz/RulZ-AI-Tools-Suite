"""0.2.2, fix round 2, item 1: a move aside whose undo was not complete is never reported as "nothing was changed",
and the app does not go on as if it were. Both ways into the move: a rebuild the user asked for, and a damaged index.
Index level, in tmp folders (no Library is built)."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from rulz_model_library import index as index_mod
from rulz_model_library.index import Index

JUNK = b'not a database ' * 300
WAL = b'old wal'


def half_undone(real):
    """os.rename for the index module, by call order: the 1st rename (index.sqlite aside) works, the 2nd (its -wal)
    fails, and the 3rd (the undo of the 1st) fails too. Later calls work."""
    calls: list[tuple[str, str]] = []

    def rename(src, dst, *a, **k):
        calls.append((Path(src).name, Path(dst).name))
        if len(calls) in (2, 3):
            raise PermissionError(13, 'The file is in use', str(src))
        return real(src, dst, *a, **k)

    return rename, calls


def check_half_undone(folder: Path, err: BaseException, calls: list[tuple[str, str]], label: str, old: bytes) -> None:
    (kept,) = [p for p in folder.iterdir() if ('.%s-' % label) in p.name]
    # the calls were the ones this test means: index.sqlite aside, its -wal aside (refused), the undo (refused)
    assert calls[0] == ('index.sqlite', kept.name)
    assert calls[1] == ('index.sqlite-wal', kept.name + '-wal')
    assert calls[2] == (kept.name, 'index.sqlite')
    msg = str(err)
    assert 'Nothing was changed' not in msg
    assert 'nothing was changed' not in msg.lower()
    assert kept.name in msg and 'could not be put back' in msg  # what is where
    assert kept.read_bytes() == old  # the old index is kept (renamed), not deleted
    assert (folder / 'index.sqlite-wal').read_bytes() == WAL  # its -wal still has its own name and its bytes
    assert not os.path.lexists(folder / 'index.sqlite')  # no new, empty index was made next to the old -wal


def test_a_requested_rebuild_whose_move_is_half_undone_stops_the_start(tmp_path, monkeypatch):
    path = tmp_path / 'index.sqlite'
    Index(path).close()
    old = path.read_bytes()
    Path(str(path) + '-wal').write_bytes(WAL)
    rename, calls = half_undone(os.rename)
    with monkeypatch.context() as m:
        m.setattr(index_mod.os, 'rename', rename)
        with pytest.raises(index_mod.IndexMoveError) as err:
            Index(path, rebuild=True)
    check_half_undone(tmp_path, err.value, calls, 'before-rebuild', old)


def test_a_damaged_index_whose_move_is_half_undone_says_what_is_where(tmp_path, monkeypatch):
    path = tmp_path / 'index.sqlite'
    path.write_bytes(JUNK)
    Path(str(path) + '-wal').write_bytes(WAL)
    rename, calls = half_undone(os.rename)
    with monkeypatch.context() as m:
        m.setattr(index_mod.os, 'rename', rename)
        with pytest.raises(index_mod.IndexMoveError) as err:
            Index(path)
    check_half_undone(tmp_path, err.value, calls, 'broken', JUNK)


def test_a_move_whose_undo_was_complete_still_says_nothing_was_changed(tmp_path, monkeypatch):
    """The usual failed move (the undo works) keeps its message, and a requested rebuild goes on with the old index."""
    path = tmp_path / 'index.sqlite'
    Index(path).close()
    Path(str(path) + '-wal').write_bytes(WAL)
    real = os.rename

    def refuse_wal(src, dst, *a, **k):
        if str(src).endswith('-wal'):
            raise PermissionError(13, 'The file is in use', str(src))
        return real(src, dst, *a, **k)

    with monkeypatch.context() as m:
        m.setattr(index_mod.os, 'rename', refuse_wal)
        idx = Index(path, rebuild=True)
    try:
        assert 'in use' in idx.rebuild_failed and idx.replaced is None
        assert not [p for p in tmp_path.iterdir() if '.before-rebuild-' in p.name]
    finally:
        idx.close()

    # The message itself, through the damaged-index path (it is raised there; a requested rebuild keeps only the
    # cause): a junk index with a -wal, the -wal rename refused, the undo of index.sqlite's rename working.
    damaged = tmp_path / 'damaged'
    damaged.mkdir()
    junk = damaged / 'index.sqlite'
    junk.write_bytes(JUNK)
    Path(str(junk) + '-wal').write_bytes(WAL)
    with monkeypatch.context() as m:
        m.setattr(index_mod.os, 'rename', refuse_wal)
        with pytest.raises(index_mod.IndexMoveError) as err:
            Index(junk)
    assert type(err.value) is index_mod.IndexMoveError  # not the "could not be undone" kind
    assert 'Nothing was changed' in str(err.value)
    assert junk.read_bytes() == JUNK and Path(str(junk) + '-wal').read_bytes() == WAL
    assert not [p for p in damaged.iterdir() if '.broken-' in p.name]
