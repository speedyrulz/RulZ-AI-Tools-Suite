"""The library and batch fixes of the audit of 26 December 2026."""

from __future__ import annotations

import dataclasses
import threading

import pytest

from posematch import batch
from posematch.batch import BatchSettings, match_input
from posematch.engine.fake import FakeEngine, fake_person
from posematch.library import add_sources, connect, group_similar, index_library
from posematch.library import grouping as grouping_module
from posematch.library import rank as rank_module
from posematch.library import scan as scan_module
from posematch.library.view import ViewFilters
from test_batch import BURSTS, SETTINGS, key, library, normal_search


# -- a stop while the folders are listed ----------------------------------------------------------


def _empty_images(folder, count):
    folder.mkdir()
    for i in range(count):
        (folder / f"{i:03d}.png").write_bytes(b"")
    return folder


def _members(data):
    conn = connect(data)
    try:
        return {row[0] for row in conn.execute("SELECT f.path FROM files f JOIN source_files s ON s.file_id = f.id")}
    finally:
        conn.close()


def test_a_stop_is_answered_while_the_folders_are_listed(tmp_path, monkeypatch):
    first, second = _empty_images(tmp_path / "a", 5), _empty_images(tmp_path / "b", 400)
    data = tmp_path / "data"
    add_sources(data, "L", [first, second])
    monkeypatch.setattr(scan_module, "_ASK_S", 0.0, raising=False)  # asked at every chance
    looked_at, callers = [], set()
    real = scan_module._stat
    monkeypatch.setattr(scan_module, "_stat", lambda path: (looked_at.append(path), real(path))[1])

    def should_stop():
        callers.add(threading.get_ident())
        return len(looked_at) >= 100

    summary = index_library(data, "L", FakeEngine(), "cpu", should_stop=should_stop)
    assert summary.stopped and summary.analysed_now == 0
    assert len(looked_at) < 405, "the listing went on to its end"
    assert callers == {threading.get_ident()}  # it may serve a search, so never from a helper thread
    # The source listed to its end is saved. The other one was not reached; that is no missing drive.
    assert len(_members(data)) == summary.members == 5
    assert summary.not_listed == 0 and summary.missing_sources == [] and summary.incomplete_sources == []


def test_a_stopped_listing_takes_nothing_out_of_the_library(tmp_path, monkeypatch):
    folder = _empty_images(tmp_path / "a", 200)
    data = tmp_path / "data"
    add_sources(data, "L", [folder])
    monkeypatch.setattr(scan_module, "_ASK_S", 1000.0, raising=False)  # a short listing is done to its end
    assert index_library(data, "L", FakeEngine(), "cpu", should_stop=lambda: True).stopped
    before = _members(data)
    assert len(before) == 200
    for i in range(100, 200):
        (folder / f"{i:03d}.png").unlink()
    monkeypatch.setattr(scan_module, "_ASK_S", 0.0, raising=False)
    assert index_library(data, "L", FakeEngine(), "cpu", should_stop=lambda: True).stopped
    assert _members(data) == before
    index_library(data, "L", FakeEngine(), "cpu")
    assert len(_members(data)) == 100


# -- a batch makes no more than it shows ------------------------------------------------------------


@pytest.mark.parametrize("first", [1, 2, 5])
@pytest.mark.parametrize("name", list(SETTINGS))
def test_the_matches_are_the_same_however_few_entries_are_made_first(tmp_path, monkeypatch, name, first):
    refset = library(tmp_path)
    person = fake_person(30, raised_arm=True)
    whole = [key(e) for e in normal_search(refset, person, SETTINGS[name])]
    monkeypatch.setattr(rank_module, "_TOP_ROWS", first, raising=False)
    assert [key(e) for e in match_input(refset, person, SETTINGS[name])] == whole != []


def test_a_batch_makes_entries_only_for_the_top_of_a_big_library(tmp_path, monkeypatch):
    refset = library(tmp_path, BURSTS)  # 30 pictures
    person = fake_person(10)
    monkeypatch.setattr(rank_module, "_TOP_ROWS", 4, raising=False)
    made = []
    real = batch.rank_references

    def watched(*args, **kwargs):
        result = real(*args, **kwargs)
        made.append(len(result.people))
        return result

    monkeypatch.setattr(batch, "rank_references", watched)
    assert len(match_input(refset, person, BatchSettings(top_n=3))) == 3
    assert made.pop() == 4
    assert len(match_input(refset, person, BatchSettings(top_n=6))) == 6
    assert made.pop() == 20  # 4, then 16 more
    # Nobody after the 4 best can reach the minimum score either, so no more are made.
    assert match_input(refset, person, BatchSettings(filters=ViewFilters(min_score=99.9))) == []
    assert made.pop() == 4
    # A filter that lets nobody through: all of them are looked at, and the answer is none.
    assert match_input(refset, person, BatchSettings(filters=ViewFilters(min_limbs=11))) == []
    assert made.pop() == 30


# -- grouping stops at the last group that is shown -------------------------------------------------


def test_a_batch_with_grouping_compares_only_until_it_has_its_groups(tmp_path, monkeypatch):
    refset = library(tmp_path, tuple((f"r{i:02d}.png", -170 + 20 * i, {}) for i in range(17)))
    person = fake_person(10)
    # Every picture is a group of its own.
    settings = BatchSettings(group=True, group_limit=100.0, top_n=3, allow_mirror=False)
    compared = []
    real = grouping_module._compare
    monkeypatch.setattr(grouping_module, "_compare", lambda *a: (compared.append(1), real(*a))[1])
    found = match_input(refset, person, settings)
    plain = match_input(refset, person, dataclasses.replace(settings, group=False))
    assert [key(e) for e in found] == [key(e) for e in plain] and len(found) == 3
    assert len(compared) == 2  # nothing is compared with the last one: only its best is shown


@pytest.mark.parametrize("limit", [0.0, 85.0, 100.0])
def test_the_first_groups_are_those_of_a_whole_run(tmp_path, limit):
    refset = library(tmp_path, BURSTS)
    rows = list(range(len(refset.rows)))
    ids = [(refset.rows[i].file_id, 0, False) for i in rows]
    whole = group_similar(ids, refset.ref_joints[rows], refset.ref_conf[rows], limit=limit)
    for most in range(1, len(whole.groups) + 3):
        part = group_similar(ids, refset.ref_joints[rows], refset.ref_conf[rows], limit=limit, most=most)
        assert [g[0] for g in part.groups] == [g[0] for g in whole.groups][:most]
        assert part.groups[:most - 1] == whole.groups[:most - 1]
