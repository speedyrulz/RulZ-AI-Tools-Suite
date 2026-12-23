"""Speed audit of 2026-12 (0.3.3): the ranking does less work and gives the same answer."""

from __future__ import annotations

import dataclasses

import numpy as np

from posematch.contract import SWAP_INDEX, facing_camera_person
from posematch.engine.fake import FakeEngine, make_fake_image
from posematch.library import add_sources, index_library, load_reference_set, rank_references
from posematch.library.thumbs import thumbs_dir
from posematch.scoring import batch


def _refset(tmp_path):
    # the same pose under names in another order than they were made, and two other poses
    for name, yaw in (("m", 0), ("b", 0), ("z", 0), ("a", 60), ("k", 0), ("c", -90)):
        make_fake_image(tmp_path / "refs" / f"{name}.png", yaw)
    data = tmp_path / "data"
    add_sources(data, "L", [tmp_path / "refs"])
    index_library(data, "L", FakeEngine())
    return data, load_reference_set(data, "L", FakeEngine.engine_id, True)


def test_equal_scores_stay_in_key_order(tmp_path):
    _data, refset = _refset(tmp_path)
    assert [r.key for r in refset.rows] == sorted(r.key for r in refset.rows)
    ranked = rank_references(refset, facing_camera_person()).ranked
    assert len({e.total for e in ranked}) < len(ranked)  # there are equal scores
    assert ranked == sorted(ranked, key=lambda e: (-e.total, e.key))


def test_thumbnail_paths_are_the_files_in_the_folder(tmp_path):
    data, refset = _refset(tmp_path)
    assert {r.thumbnail for r in refset.rows} == {str(p) for p in thumbs_dir(data).iterdir()}


def test_the_mirrored_rows_are_the_scores_of_the_mirrored_people():
    rng = np.random.default_rng(3)
    joints = facing_camera_person().joints3d + rng.normal(0.0, 0.2, (40, 17, 3))
    conf = rng.uniform(0.2, 1.0, (40, 17)).astype(np.float32)
    joints_before, conf_before = joints.copy(), conf.copy()
    query = dataclasses.replace(facing_camera_person())
    both = batch.compare_batch(query, joints, conf, True).rows
    flipped = joints[:, SWAP_INDEX] * np.array([-1.0, 1.0, 1.0])
    normal = batch.compare_batch(query, joints, conf, False).rows
    mirrored = batch.compare_batch(query, flipped, conf[:, SWAP_INDEX], False).rows
    for key, value in both.items():
        np.testing.assert_array_equal(value, np.concatenate([normal[key], mirrored[key]]), err_msg=key)
    assert (joints == joints_before).all() and (conf == conf_before).all()  # the input is not changed
