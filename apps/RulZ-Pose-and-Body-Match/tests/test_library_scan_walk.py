"""Listing a folder source: the real path is asked of the disk only where it can differ
(the root and junctions), and junction loops are still listed once."""

import os
import subprocess

import pytest

from posematch.library import scan
from posematch.library.scan import list_source
from posematch.library.store import SourceInfo


def _src(path, recursive=True):
    return SourceInfo(id=1, path=str(path), kind="folder", recursive=recursive)


def _tree(root, depth=3, width=3):
    """A plain folder tree with one image in every folder."""
    made = []

    def build(folder, level):
        folder.mkdir(parents=True, exist_ok=True)
        img = folder / "a.jpg"
        img.write_bytes(b"x")
        made.append(str(img))
        if level < depth:
            for i in range(width):
                build(folder / f"sub{i}", level + 1)

    build(root, 0)
    return sorted(made)


def _junction(link, target):
    if os.name != "nt":
        try:
            os.symlink(target, link, target_is_directory=True)
        except OSError:
            return False
        return False  # symlinks are never entered; junction tests need Windows
    done = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True)
    return done.returncode == 0 and os.path.isjunction(link)


def _remove_junction(link):
    if os.path.isjunction(link):
        os.rmdir(link)


def test_a_plain_tree_asks_for_the_real_path_once(tmp_path, monkeypatch):
    expected = _tree(tmp_path / "lib")  # 1 + 3 + 9 + 27 = 40 folders
    calls = []
    real_realpath = os.path.realpath

    def counting(p, *a, **k):
        calls.append(p)
        return real_realpath(p, *a, **k)

    monkeypatch.setattr(scan.os.path, "realpath", counting)
    listing = list_source(_src(tmp_path / "lib"))
    assert listing.complete and listing.problems == []
    assert listing.found == expected
    assert len(calls) == 1  # was one per folder (40)


def test_not_recursive_lists_only_the_top_folder(tmp_path):
    _tree(tmp_path / "lib", depth=1)
    listing = list_source(_src(tmp_path / "lib", recursive=False))
    assert listing.found == [str(tmp_path / "lib" / "a.jpg")]


def test_a_junction_loop_is_listed_once(tmp_path):
    root = tmp_path / "lib"
    expected = _tree(root, depth=1)
    loop = root / "sub0" / "back"
    if not _junction(loop, root):
        pytest.skip("cannot create a junction here")
    try:
        listing = list_source(_src(root))
        assert listing.complete
        assert listing.found == expected
    finally:
        _remove_junction(loop)


def test_a_junction_to_a_folder_already_listed_is_not_listed_twice(tmp_path):
    root = tmp_path / "lib"
    expected = _tree(root, depth=1)
    alias = root / "zz_alias"
    if not _junction(alias, root / "sub1"):
        pytest.skip("cannot create a junction here")
    try:
        listing = list_source(_src(root))
        assert listing.complete
        # sub1's image appears once, under whichever spelling was walked first
        assert len(listing.found) == len(expected)
        names = sorted(os.path.normcase(os.path.realpath(p)) for p in listing.found)
        assert names == sorted(os.path.normcase(p) for p in expected)
    finally:
        _remove_junction(alias)


def test_a_folder_under_a_junction_root_is_deduplicated_with_its_real_spelling(tmp_path):
    real = tmp_path / "real"
    expected = _tree(real, depth=2, width=2)
    outer = tmp_path / "outer"
    outer.mkdir()
    link = outer / "via"
    if not _junction(link, real):
        pytest.skip("cannot create a junction here")
    back = real / "sub0" / "to_real_sub1"
    if not _junction(back, real / "sub1"):
        _remove_junction(link)
        pytest.skip("cannot create a junction here")
    try:
        listing = list_source(_src(outer))
        assert listing.complete
        # every image once, though real/sub1 is reachable as via/sub1 and via/sub0/to_real_sub1
        assert len(listing.found) == len(expected)
    finally:
        _remove_junction(back)
        _remove_junction(link)


def test_unreadable_folder_details_mean_resolve_later():
    class Entry:
        def is_junction(self):
            return False

        def stat(self, follow_symlinks=True):
            raise OSError("details unavailable")

    if os.name == "nt":
        assert scan._is_reparse_dir(Entry()) is True  # its real path is asked later, as before
    else:
        assert scan._is_reparse_dir(Entry()) is False  # stat is never called off Windows
