"""The grid pages of an exported LoRA test read their pictures several at once (loratest_export._build_grid_page) and
come out as before. Counted by thread, never timed."""
import json
import sys
import threading
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

pytest.importorskip("matplotlib")

from rulztrainer import loratest_export as LE  # noqa: E402
from rulztrainer import pictures  # noqa: E402
from test_loratest_export import _synthetic_test_dir  # noqa: E402


def test_a_pages_pictures_are_read_on_threads_and_once_each(tmp_path, monkeypatch):
    test_dir = _synthetic_test_dir(tmp_path)  # 24 cells, one picture missing
    real, seen = Image.open, []

    def fn(fp, *a, **k):
        seen.append((str(fp), threading.current_thread() is threading.main_thread()))
        return real(fp, *a, **k)

    monkeypatch.setattr(Image, "open", fn)
    monkeypatch.setattr(pictures.os, "cpu_count", lambda: 4)
    pages = LE.export_grid_pages(test_dir, cell=64)
    cells = [x for x in seen if "images" in Path(x[0]).parts]
    assert len(pages) == 1 and len(cells) == len(set(cells)) == 23
    assert not any(main for _, main in cells)


@pytest.mark.parametrize("complete", [True, False])
def test_the_grid_is_the_one_a_single_core_makes(tmp_path, monkeypatch, complete):
    test_dir = _synthetic_test_dir(tmp_path, complete=complete)
    pics = sorted((test_dir / "images").rglob("*.png"))
    pics[0].write_bytes(b"not a picture")  # a "missing" box, as an unreadable picture always was
    Image.new("RGB", (90, 40), (10, 200, 30)).save(pics[1])  # not square: on a card
    Image.new("RGB", (64, 64), (200, 10, 30)).save(pics[2])  # the cell's own size
    results = json.loads((test_dir / "results.json").read_text(encoding="utf-8"))
    results["cells"][5]["image"] = "../outside.png"  # never read
    Image.new("RGB", (64, 64)).save(test_dir.parent / "outside.png")
    (test_dir / "results.json").write_text(json.dumps(results), encoding="utf-8")
    made = []
    for cores in (4, 1):
        monkeypatch.setattr(pictures.os, "cpu_count", lambda cores=cores: cores)
        made.append([p.read_bytes() for p in LE.export_grid_pages(test_dir, cell=64, max_cols=4, max_rows=3)])
    assert made[0] == made[1] and len(made[0]) == 4


def test_a_test_without_cells_or_with_one_still_exports(tmp_path):
    test_dir = _synthetic_test_dir(tmp_path)
    results = json.loads((test_dir / "results.json").read_text(encoding="utf-8"))
    for n in (1, 0):
        (test_dir / "results.json").write_text(json.dumps({**results, "cells": results["cells"][:n]}), encoding="utf-8")
        assert LE.export_grid_pages(test_dir, cell=64)[0].is_file()
