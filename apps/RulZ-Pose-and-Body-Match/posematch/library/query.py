"""The input image of a ranking: analyse it through a runner, order its people by prominence."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from posematch.contract import Person
from posematch.engine.prominence import sort_by_prominence


@dataclass
class InputAnalysis:
    people: list[Person]  # most prominent first
    width: int
    height: int


def analyse_input(runner, image_path: str | Path) -> InputAnalysis:
    """Analyse the image through `runner` (an EngineWorker or an InProcessRunner) and sort the
    people by prominence. ImageReadError if the image cannot be read: that is found before the
    model is loaded. Load errors, NotEnoughVramError and EngineAnalyseError (a crash or timeout
    included) propagate."""
    found = runner.analyse_file(image_path)
    return InputAnalysis(
        sort_by_prominence(found.people, found.width, found.height), found.width, found.height
    )
