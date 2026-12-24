"""Coverage and facing filters on a ranking (docs/library.md section 11)."""

from __future__ import annotations

import dataclasses
import os

import numpy as np
import pytest

from posematch.contract import JOINT_INDEX, facing_camera_person, person_from_joints3d
from posematch.library import add_sources, connect, rank_library
from posematch.library.rank import RankedEntry
from posematch.library.scan import scan_library
from posematch.library.store import get_library_id, save_analysis
from posematch.library.view import (
    FACING_GROUPS,
    ViewFilters,
    facing_counts,
    facing_group,
    visible_entries,
)


def _entry(name, total, yaw, limbs=10, arms=True, legs=True) -> RankedEntry:
    return RankedEntry(
        name, name, total, total, total, 0.0, False, limbs, False, None, yaw, 1, None,
        arms_in_frame=arms, legs_in_frame=legs,
    )


ENTRIES = [
    _entry("a", 90.0, 0.0),
    _entry("b", 80.0, -45.0, limbs=6, legs=False),
    _entry("c", 70.0, 90.0, arms=False),
    _entry("d", 60.0, 180.0, limbs=4, arms=False, legs=False),
    _entry("e", 50.0, None),
    _entry("f", 40.0, -140.0),
]


def _names(entries):
    return "".join(e.key for e in entries)


@pytest.mark.parametrize("yaw,group", [
    (0.0, "front"), (22.4, "front"), (22.5, "three_quarter"), (67.4, "three_quarter"), (67.5, "profile"),
    (112.4, "profile"), (112.5, "back"), (157.5, "back"), (180.0, "back"),
])
def test_facing_group_borders_on_both_sides(yaw, group):
    assert facing_group(yaw) == facing_group(-yaw) == group
    assert facing_group(None) is None


def test_the_defaults_show_what_the_minimum_score_and_top_n_showed_before():
    assert not ViewFilters().narrows and not ViewFilters(min_score=50).narrows
    for low, top in ((0.0, 200), (60.0, 2), (95.0, 5), (0.0, 0)):
        assert visible_entries(ENTRIES, ViewFilters(min_score=low), top) == [
            e for e in ENTRIES if e.total >= low
        ][:top]


@pytest.mark.parametrize("filters,shown", [
    (ViewFilters(facings={"front"}), "a"),
    (ViewFilters(facings={"back", "profile"}), "cdf"),
    (ViewFilters(arms_in_frame=True), "abef"),
    (ViewFilters(legs_in_frame=True), "acef"),
    (ViewFilters(min_limbs=6), "abcef"),
    (ViewFilters(min_limbs=7, legs_in_frame=True, arms_in_frame=True, min_score=45), "ae"),
    (ViewFilters(facings=set(FACING_GROUPS)), "abcdf"),
])
def test_each_filter_keeps_the_order(filters, shown):
    assert filters.narrows
    assert _names(visible_entries(ENTRIES, filters, 100)) == shown


def test_top_n_counts_after_the_filters():
    assert _names(visible_entries(ENTRIES, ViewFilters(legs_in_frame=True), 2)) == "ac"
    assert _names(visible_entries(ENTRIES, ViewFilters(facings={"back"}), 1)) == "d"


def test_facing_counts_ignore_the_facing_filter_and_top_n():
    everything = {"front": 1, "three_quarter": 1, "profile": 1, "back": 2}
    assert facing_counts(ENTRIES, ViewFilters()) == everything
    assert facing_counts(ENTRIES, ViewFilters(facings={"front"})) == everything
    assert facing_counts(ENTRIES, ViewFilters(min_score=65, legs_in_frame=True, facings={"back"})) == {
        "front": 1, "three_quarter": 0, "profile": 1, "back": 0,
    }


def test_unknown_facing_group_is_rejected():
    with pytest.raises(ValueError):
        ViewFilters(facings={"sideways"})


def test_in_frame_flags_of_a_ranking(tmp_path):
    hidden = {
        "all": (),
        "nowrist": ("left_wrist",),
        "noelbow": ("right_elbow",),
        "noankle": ("right_ankle",),
        "noface": ("nose", "left_ear", "right_ear"),
    }
    data, folder = tmp_path / "data", tmp_path / "refs"
    folder.mkdir()
    for name in hidden:
        (folder / f"{name}.png").write_bytes(b"x")
    add_sources(data, "L", [folder])
    conn = connect(data)
    try:
        scan_library(conn, get_library_id(conn, "L"))
        for file_id, path in [tuple(r) for r in conn.execute("SELECT id, path FROM files")]:
            conf = np.ones(17, dtype=np.float32)
            for joint in hidden[os.path.basename(path)[:-4]]:
                conf[JOINT_INDEX[joint]] = 0.2
            st = os.stat(path)
            save_analysis(
                conn, file_id, "e", True, size=st.st_size, mtime_ns=st.st_mtime_ns, status="ok",
                error=None, width=512, height=768, analyse_s=0.0,
                people=[person_from_joints3d(facing_camera_person().joints3d, conf)],
            )
    finally:
        conn.close()
    result = rank_library(data, "L", "e", True, facing_camera_person())
    flags = {os.path.basename(e.path)[:-4]: (e.arms_in_frame, e.legs_in_frame) for e in result.ranked}
    assert flags == {
        "all": (True, True), "nowrist": (False, True), "noelbow": (False, True),
        "noankle": (True, False), "noface": (True, True),
    }
    keys = set(result.to_dict()["ranked"][0])
    not_in_dict = {"arms_in_frame", "legs_in_frame", "file_id", "person", "box", "image_size", "row"}
    assert not keys & not_in_dict
    assert keys == {f.name for f in dataclasses.fields(RankedEntry)} - not_in_dict


def test_hidden_keys_are_never_shown_or_counted_and_are_no_search_option():
    filters = ViewFilters(hidden={"a", "not there"})
    assert filters.hidden == frozenset({"a", "not there"}) and not filters.narrows
    entries = [_entry("a", 90.0, 0.0), _entry("b", 80.0, 90.0), _entry("c", 70.0, 180.0)]
    assert _names(visible_entries(entries, filters, 1)) == "b"  # Show top counts after it
    assert facing_counts(entries, filters) == {"front": 0, "three_quarter": 0, "profile": 1, "back": 1}
    assert _names(visible_entries(entries, ViewFilters(), 200)) == "abc"
    assert visible_entries(entries, ViewFilters(hidden={"a", "b", "c"}), 200) == []
