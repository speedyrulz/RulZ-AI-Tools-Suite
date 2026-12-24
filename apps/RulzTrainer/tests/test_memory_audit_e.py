"""Peak memory of the dataset check, the LoRA-test export, the training-maps readers and the classic page's GPU work:
less is held, and the results are the same."""
from __future__ import annotations

import gc
import json
import sys
import tracemalloc
import weakref
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import datacheck, trainmaps  # noqa: E402
from rulztrainer import loratest_export as LE  # noqa: E402

# ---------------------------------------------------------------- near-duplicate grouping


def _descriptors(n: int, copies: int, seed: int) -> tuple[list[str], np.ndarray]:
    """n unit descriptors, `copies` of them near copies of earlier ones (several rounds of grouping)."""
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((n, 64)).astype(np.float32)
    for k in range(copies):
        mat[n - 1 - k] = mat[k % 11] + rng.standard_normal(64).astype(np.float32) * (0.05 + 0.6 * (k % 7) / 7)
    mat /= np.linalg.norm(mat, axis=1, keepdims=True)
    return [f"{i:05d}.jpg" for i in range(n)], mat


def _settle_with_index_arrays(names, mat):
    """settle_duplicates as it read the pairs before: a copy of sims for the photos left, indexed by triu_indices."""
    from rulztrainer.copycheck import copy_limit
    from rulztrainer.likeness import reference_ceiling

    mat = np.asarray(mat, dtype=np.float32)
    sims = mat @ mat.T
    left = list(range(len(names)))
    pairs: list = []
    limit, baseline = datacheck.COPY_MAX, None
    while len(left) >= 2:
        baseline = reference_ceiling(mat[left])
        limit = copy_limit(datacheck.COPY_MAX, baseline)
        ii, jj = np.triu_indices(len(left), k=1)
        scores = sims[np.ix_(left, left)][ii, jj]
        hit = np.flatnonzero(scores > limit)
        if not len(hit):
            break
        found = [(names[left[ii[h]]], names[left[jj[h]]], float(scores[h])) for h in hit]
        pairs += found
        aside = {n for g in datacheck.group_pairs(found) for n in g["files"][1:]}
        left = [k for k in left if names[k] not in aside]
    return float(limit), baseline, datacheck.group_pairs(sorted(pairs, key=lambda p: -p[2]))


@pytest.mark.parametrize("n,copies", [(0, 0), (1, 0), (2, 1), (120, 0), (400, 150)])
def test_duplicate_grouping_gives_what_it_gave(n, copies):
    names, mat = _descriptors(n, copies, seed=3) if n else ([], np.zeros((0, 64), dtype=np.float32))
    got = datacheck.settle_duplicates(names, mat)
    assert got == _settle_with_index_arrays(names, mat)
    if copies > 1:
        assert got[2]  # (the case does find groups)


def test_duplicate_grouping_holds_little_beside_the_scores_matrix():
    n = 1500
    names, mat = _descriptors(n, 40, seed=5)
    datacheck.settle_duplicates(names[:30], mat[:30])  # (the imports are not counted)
    tracemalloc.start()
    try:
        datacheck.settle_duplicates(names, mat)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    # sims (4 n^2) and reference_ceiling's own product (4 n^2); the index arrays made it 18 n^2
    assert peak < 11 * n * n


def test_the_copy_detector_is_let_go_before_the_face_and_pose_models(tmp_path, monkeypatch):
    for i in range(3):
        Image.new("RGB", (64, 64), (40 * i, 80, 120)).save(tmp_path / f"{i}.png")
    seen: dict = {}

    class Checker:
        def embed(self, path):
            v = np.zeros(8, dtype=np.float32)
            v[int(Path(path).stem)] = 1.0
            return v

    def make_checker(models_dir, device):
        checker = Checker()
        seen["ref"] = weakref.ref(checker)
        return checker

    def no_model(*args):
        gc.collect()
        seen.setdefault("alive", []).append(seen["ref"]() is not None)
        raise RuntimeError("no model in a test")

    monkeypatch.setattr(datacheck, "_make_checker", make_checker)
    monkeypatch.setattr(datacheck, "_make_face_scorer", no_model)
    monkeypatch.setattr(datacheck, "_make_body_scorer", no_model)
    datacheck.run_check(tmp_path)
    assert seen["alive"] == [False, False]


# ---------------------------------------------------------------- the LoRA-test export


def _test_folder(tmp_path: Path, n_cols: int = 20) -> Path:
    """A test folder of n_cols contestants at one strength, two seeds: three grid pages at 8 columns each."""
    d = tmp_path / "t1"
    contestants = [{"id": f"c{i}", "label": f"lora {i}", "kind": "file"} for i in range(n_cols)]
    cells = []
    for i in range(n_cols):
        for seed in (1, 2):
            rel = f"images/c{i}/s1.00_p0_seed{seed}.png"
            (d / rel).parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (32, 32), (i * 11 % 256, seed * 90, 100)).save(d / rel)
            cells.append({"contestant": f"c{i}", "strength": 1.0, "prompt": 0, "seed": seed, "image": rel,
                          "combined": 50.0 + i})
    spec = {"version": 1, "test_id": "t1", "name": "memory", "contestants": contestants, "soups": [],
            "prompts": ["a photo"], "prompt_kinds": ["face"], "seeds": [1, 2], "strengths": [1.0]}
    results = {"version": 1, "test_id": "t1", "complete": True, "contestants": contestants, "cells": cells,
               "columns": [{"contestant": f"c{i}", "strength": 1.0, "combined": 50.0 + i, "n": 2}
                           for i in range(n_cols)]}
    (d / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    (d / "results.json").write_text(json.dumps(results), encoding="utf-8")
    return d


def _watch_pages(monkeypatch) -> list[int]:
    """How many earlier pages are still alive each time a grid page is built."""
    real, refs, alive = LE._build_grid_page, [], []

    def build(*args, **kwargs):
        alive.append(sum(r() is not None for r in refs))
        page = real(*args, **kwargs)
        refs.append(weakref.ref(page))
        return page

    monkeypatch.setattr(LE, "_build_grid_page", build)
    return alive


def test_grid_export_holds_one_page_and_writes_the_same_bytes(tmp_path, monkeypatch):
    d = _test_folder(tmp_path)
    # the pages as they were written before: all built first, then saved
    root, spec, results = LE._load_test(d, None)
    _c, _s, rows, cols = LE._grid_axes(spec, results)
    winner = None
    pages = [LE._build_grid_page(root, spec, results, r, c, LE._cell_lookup(results), LE._column_lookup(results),
                                 winner, cell=48)
             for r in LE._paginate_slices(rows, LE.DEFAULT_MAX_ROWS)
             for c in LE._paginate_slices(cols, LE.DEFAULT_MAX_COLS)]
    want = []
    for i, im in enumerate(pages):
        out = tmp_path / f"want{i}.jpg"
        im.save(out, format="JPEG", quality=95, subsampling=0)
        want.append(out.read_bytes())
    del pages, im

    alive = _watch_pages(monkeypatch)
    paths = LE.export_grid_pages(d, cell=48)
    assert alive == [0, 0, 0]
    assert [p.name for p in paths] == ["grid_01.jpg", "grid_02.jpg", "grid_03.jpg"]
    assert [p.read_bytes() for p in paths] == want
    assert sorted(p.name for p in (d / "export").iterdir()) == [p.name for p in paths]


@pytest.mark.parametrize("kind", ["grid", "pdf"])
def test_a_failing_page_leaves_the_old_export_as_it_was(tmp_path, monkeypatch, kind):
    if kind == "pdf":
        pytest.importorskip("matplotlib")
    d = _test_folder(tmp_path)
    export = d / "export"
    export.mkdir()
    old = {"grid": "grid.jpg", "pdf": "report.pdf"}[kind]
    (export / old).write_bytes(b"old export")
    real, built = LE._build_grid_page, []

    def build(*args, **kwargs):
        if built:
            raise MemoryError("second page")
        built.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(LE, "_build_grid_page", build)
    with pytest.raises(MemoryError):
        (LE.export_grid_pages if kind == "grid" else LE.export_pdf)(d, cell=48)
    assert [p.name for p in export.iterdir()] == [old]
    assert (export / old).read_bytes() == b"old export"


def test_a_bad_cell_size_is_refused_before_anything_is_made(tmp_path):
    d = _test_folder(tmp_path, n_cols=2)
    with pytest.raises(ValueError):
        LE.export_grid_pages(d, cell=0)
    assert not (d / "export").exists()


def test_the_report_holds_one_grid_page(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    d = _test_folder(tmp_path)
    alive = _watch_pages(monkeypatch)
    out = LE.export_pdf(d, cell=48)
    assert alive == [0, 0, 0]
    assert out.read_bytes().startswith(b"%PDF") and [p.name for p in out.parent.iterdir()] == ["report.pdf"]


# ---------------------------------------------------------------- the training maps


def _maps_folder(tmp_path: Path) -> Path:
    d = tmp_path / trainmaps.DIRNAME
    d.mkdir()
    (d / "probes.json").write_text(json.dumps({"probes": [{"id": "0"}], "sigmas": [0.5]}), encoding="utf-8")
    values = [float(f"{x:.4g}") for x in np.random.default_rng(1).integers(1, 400, 48 * 48) / 997.0]
    values[:4] = [0.0, -0.0, 2, 1e-7]  # (kept as written: the zero's sign and a whole number)
    g = {"w": 48, "h": 48, "v": values}
    with open(d / "maps.jsonl", "w", encoding="utf-8") as f:
        for step in range(12):
            level = {"loss": g, "effect": g, "attn": g, "attn_by": {"a": g, "b": g}, "odd": {"v": "text"}}
            f.write(json.dumps({"step": step, "epoch": step / 4, "maps": {"0": {"0.5": level}}, "bleed": 0.5}) + "\n")
        f.write(json.dumps({"step": 12, "maps": {"0": 3}}) + "\n")  # (read as before: taken as it is)
        f.write('{"step": 13, "ma')  # (a line still being written)
    return d


def _readers():
    def classic(d):
        import webui

        return webui.read_maps_dir(d)

    def new_ui(d):
        from rulztrainer.app import runview

        return runview._read_maps(d)

    return {"trainmaps": lambda d: trainmaps.read(d.parent), "runview": new_ui, "webui": classic}


@pytest.mark.parametrize("reader", ["trainmaps", "runview", "webui"])
def test_maps_values_are_shared_and_unchanged(tmp_path, reader):
    d = _maps_folder(tmp_path)
    read = _readers()[reader]
    read(d)  # (imports are not counted)
    lines = (d / "maps.jsonl").read_text(encoding="utf-8").splitlines()[:-1]
    want = [json.loads(line)["maps"] for line in lines]  # plain json: what the readers gave
    gc.collect()
    tracemalloc.start()
    try:
        data = read(d)
        kept = tracemalloc.get_traced_memory()[0]
    finally:
        tracemalloc.stop()
    assert json.dumps([c["maps"] for c in data["captures"]]) == json.dumps(want)
    v = data["captures"][0]["maps"]["0"]["0.5"]["attn_by"]["b"]["v"]
    assert v[5] is data["captures"][11]["maps"]["0"]["0.5"]["loss"]["v"][5]
    values = 12 * 5 * 48 * 48
    assert kept < 16 * values  # (8 bytes a list slot and the few floats; 32 when every cell had its own)


# ---------------------------------------------------------------- the classic page's GPU work


class _Model:
    pass


@pytest.fixture
def freed(monkeypatch):
    """webui with give_memory_back watched: whether the model was still alive (and the claim held) when it ran."""
    import webui

    state: dict = {"calls": []}

    def give_back():
        state["calls"].append((state["ref"]() is not None, webui.scoreruns.claimed() is not None))

    monkeypatch.setattr(webui, "give_memory_back", give_back)
    return webui, state


def _work(state, fail):
    def work():
        model = _Model()
        state["ref"] = weakref.ref(model)
        if fail:
            raise fail("boom")
        return "scored"

    return work


@pytest.mark.parametrize("fail", [None, ValueError, KeyError])
def test_classic_scoring_gives_memory_back_before_the_claim_goes(freed, monkeypatch, fail):
    webui, state = freed
    monkeypatch.setattr(webui, "sf_claim", lambda device: (None, webui.scoreruns.claim(device)))
    fut = webui.sf_classic_score("cuda:1", _work(state, fail))
    if fail:
        with pytest.raises(fail):
            fut.result(10)
    else:
        assert fut.result(10) == ("done", "scored")
    assert state["calls"] == [(False, True)]
    assert webui.scoreruns.claimed() is None


@pytest.mark.parametrize("fail", [None, RuntimeError])
def test_the_classic_body_preview_gives_memory_back(freed, monkeypatch, fail):
    webui, state = freed
    work = _work(state, fail)
    monkeypatch.setattr(webui, "body_preview", lambda *args: work())
    if fail:
        with pytest.raises(fail):
            webui.body_preview_then_free(["a.jpg"])
    else:
        assert webui.body_preview_then_free(["a.jpg"]) == "scored"
    assert [alive for alive, _claimed in state["calls"]] == [False]
