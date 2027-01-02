"""The render helper against an instance that lies (audit of 2027-01-02, F1): nothing it sends may name a file outside
the helper's own work folder. test_renderhelper.py's world: the real bridge over a local subprocess, no GPU."""
from pathlib import Path

import pytest
from test_renderhelper import drive, read_json, world  # noqa: F401  (world: a fixture)

from rulztrainer import renderhelper as rh


@pytest.mark.parametrize("length", ["x/../../../../../../owned", "1024", 0, -1, 1.5, True, None, [1]])
def test_a_token_length_that_is_no_number_is_refused_before_anything_is_written(world, length):  # noqa: F811
    w = world
    w.prep["cfg"]["max_token_length"] = length
    w.write_prepare()
    h = w.make()
    drive(h, lambda: (w.base / "prepare/not_ready.json").exists())
    reason = read_json(w.base / "prepare/not_ready.json")["reason"]
    assert "max_token_length" in reason and "whole number" in reason
    assert not w.loads and h.next_prepare == float("inf")


def test_an_embed_is_never_written_outside_the_work_folder(world, monkeypatch):  # noqa: F811
    w = world
    outside = w.tmp / "owned" / "x.safetensors"
    monkeypatch.setattr(rh, "local_embed_path",
                        lambda cfg, prompt: Path(cfg["cache_dir"]) / "../../../owned/x.safetensors")
    w.write_prepare()
    h = w.make()
    drive(h, lambda: (w.base / "prepare/not_ready.json").exists())
    assert "leaves the helper's work folder" in read_json(w.base / "prepare/not_ready.json")["reason"]
    assert not outside.parent.exists() and not w.loads


def test_an_ordinary_token_length_still_loads(world):  # noqa: F811
    w = world
    w.prep["cfg"]["max_token_length"] = 512
    w.write_prepare()
    h = w.make()
    drive(h, lambda: (w.base / "prepare/ready.json").exists())
    assert w.loads[0][0]["max_token_length"] == 512
