"""The window shows what a render will do: the same answers check both (tests/geometry.test.ts)."""
import json
from pathlib import Path

import pytest

from upscaler.refine import areas, recipes, shots, taomate
from upscaler.job import boxes_of_shots

KNOWN = json.loads((Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "geometry.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("known", KNOWN["areaBox"])
def test_box(known):
    assert list(areas.area_box(known["w"], known["h"], known["cx"], known["cy"], known["size"])) == known["box"]


@pytest.mark.parametrize("known", KNOWN["renderSize"])
def test_size_asked_for(known):
    assert list(recipes.render_size(known["w"], known["h"], known["size"])) == known["made"]


@pytest.mark.parametrize("known", KNOWN["madeSize"])
def test_size_made(known):
    assert list(recipes.made_size(known["w"], known["h"], known["size"])) == known["made"]


@pytest.mark.parametrize("known", KNOWN["taomateSize"])
def test_size_made_by_taomate(known):
    scale, inside, made = taomate.sizes(known["w"], known["h"], known["size"])
    assert (scale, list(made)) == (known["scale"], known["made"]) and [side * scale for side in inside] == known["made"]


@pytest.mark.parametrize("known", KNOWN["cleanCuts"])
def test_cuts(known):
    assert shots.clean_cuts(known["cuts"], known["frames"]) == known["kept"]


@pytest.mark.parametrize("known", KNOWN["centreAt"])
def test_centre(known):
    start, end = known["shot"]
    around = [(0, start), (start, end), (end, end + 100)] if start else [(start, end)]
    box = {"keys": {int(frame): tuple(spot) for frame, spot in known["keys"].items()}, "moves": known["moves"]}
    own = next(boxes[0] for boxes in boxes_of_shots([box], around).values())
    assert recipes.thing_centre(own, known["frame"] - start) == pytest.approx(known["centre"])
