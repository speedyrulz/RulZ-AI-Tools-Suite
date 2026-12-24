"""Second audit of 2026-12, outside the window: image loading, the store and the scan, the command
line, the bake-off tool, card lookup, downloads and the worker client."""

from __future__ import annotations

import io
import json
import os
import ssl
import sqlite3
import urllib.error
from pathlib import Path, PureWindowsPath

import numpy as np
import pytest
from PIL import Image

from posematch import gpu, modelfiles
from posematch.engine.fake import FakeEngine, make_fake_image
from posematch.imageio import load_image
from posematch.library import add_sources, connect, index_library, list_libraries, store
from posematch.library import scan as scan_module

BAD_NAME = "bad\udc80.png"  # half a UTF-16 pair: Windows allows it in a file name


# -- image loading ----------------------------------------------------------------------------


def test_16_bit_grey_keeps_its_picture(tmp_path):
    grey = (np.arange(64 * 64, dtype=np.uint16).reshape(64, 64) * 16)
    Image.fromarray(grey).save(tmp_path / "g.png")
    rgb = load_image(tmp_path / "g.png")
    assert rgb.shape == (64, 64, 3)
    assert np.array_equal(rgb[..., 0], (grey >> 8).astype(np.uint8))


@pytest.mark.parametrize("mode,colour", [("RGB", (0, 0, 0)), ("L", 0)])
def test_a_transparent_colour_becomes_white(tmp_path, mode, colour):
    img = Image.new(mode, (8, 8), colour)
    img.putpixel((3, 3), (200, 10, 10) if mode == "RGB" else 200)
    img.save(tmp_path / "t.png", transparency=colour)
    rgb = load_image(tmp_path / "t.png")
    assert rgb[0, 0].tolist() == [255, 255, 255]
    assert rgb[3, 3].tolist() == ([200, 10, 10] if mode == "RGB" else [200] * 3)


@pytest.mark.parametrize("orientation", range(1, 9))
def test_every_orientation_is_turned_as_pillow_turns_it(tmp_path, orientation):
    from PIL import ImageOps

    pixels = np.random.default_rng(1).integers(0, 255, (6, 9, 3), dtype=np.uint8)
    exif = Image.Exif()
    exif[0x0112] = orientation
    Image.fromarray(pixels).save(tmp_path / "o.png", exif=exif)
    with Image.open(tmp_path / "o.png") as img:
        wanted = np.asarray(ImageOps.exif_transpose(img))
    assert np.array_equal(load_image(tmp_path / "o.png"), wanted)


def test_exif_that_cannot_be_written_again_does_not_refuse_the_photo(tmp_path, monkeypatch):
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.new("RGB", (9, 6)).save(tmp_path / "o.jpg", exif=exif)
    monkeypatch.setattr(Image.Exif, "tobytes", lambda *a, **k: (_ for _ in ()).throw(TypeError("bad tag")))
    assert load_image(tmp_path / "o.jpg").shape == (9, 6, 3)


def test_heic_data_under_a_jpg_name_is_read(tmp_path):
    heif = pytest.importorskip("pillow_heif")
    heif.register_heif_opener()
    Image.new("RGB", (64, 48), (200, 30, 30)).save(tmp_path / "p.heic")
    os.replace(tmp_path / "p.heic", tmp_path / "p.jpg")
    assert load_image(tmp_path / "p.jpg").shape == (48, 64, 3)


# -- the store and the scan -------------------------------------------------------------------


def _library(tmp_path, n=2):
    for i in range(n):
        make_fake_image(tmp_path / "refs" / f"{i}.png", i * 30)
    add_sources(tmp_path / "data", "L", [tmp_path / "refs"])
    return tmp_path / "data", tmp_path / "refs"


def _statuses(data):
    conn = connect(data)
    try:
        return [r[0] for r in conn.execute("SELECT status FROM analyses ORDER BY file_id")]
    finally:
        conn.close()


def test_a_name_that_cannot_be_saved_is_skipped_and_reported(tmp_path, monkeypatch):
    data, refs = _library(tmp_path)
    listing = scan_module.list_source

    def with_bad(source, *args):
        found = listing(source, *args)
        found.found.append(str(refs / BAD_NAME))
        return found

    monkeypatch.setattr(scan_module, "list_source", with_bad)
    summary = index_library(data, "L", FakeEngine(), "cpu")
    assert summary.members == 2 and summary.analysed["ok"] == 2
    assert summary.unusable_names == [str(refs / BAD_NAME)]
    with pytest.raises(store.SourceError, match="cannot be saved"):
        store.classify_source(refs / BAD_NAME)


@pytest.mark.parametrize("mtime_ns", [2**63 + 5, -(2**63) - 5])
def test_a_damaged_date_is_stored_and_stays_valid(tmp_path, monkeypatch, mtime_ns):
    data, refs = _library(tmp_path, 1)
    target, real = str(refs / "0.png"), os.stat

    class Damaged:
        def __init__(self, st):
            self._st = st

        def __getattr__(self, name):
            return mtime_ns if name == "st_mtime_ns" else getattr(self._st, name)

    def stat(path, *args, **kwargs):
        st = real(path, *args, **kwargs)
        return Damaged(st) if str(path) == target else st

    monkeypatch.setattr(os, "stat", stat)
    assert index_library(data, "L", FakeEngine(), "cpu").analysed["ok"] == 1
    assert index_library(data, "L", FakeEngine(), "cpu").already_valid == 1


def test_a_file_that_cannot_be_looked_at_keeps_its_saved_pose(tmp_path, monkeypatch):
    data, refs = _library(tmp_path)
    index_library(data, "L", FakeEngine(), "cpu")
    real = scan_module._stat
    monkeypatch.setattr(scan_module, "_stat", lambda p: (None, None) if p.endswith("0.png") else real(p))
    summary = index_library(data, "L", FakeEngine(), "cpu")
    assert summary.analysed_now == 0 and _statuses(data) == ["ok", "ok"]


def test_a_source_that_drops_during_the_scan_counts_as_missing(tmp_path, monkeypatch):
    data, refs = _library(tmp_path)
    index_library(data, "L", FakeEngine(), "cpu")

    def gone(path):
        if refs.exists():
            os.replace(refs, tmp_path / "away")
        return None, None

    monkeypatch.setattr(scan_module, "_stat", gone)
    summary = index_library(data, "L", FakeEngine(), "cpu")
    assert summary.missing_sources == [str(refs)] and summary.members == 2
    assert _statuses(data) == ["ok", "ok"]


def test_a_failed_commit_raises_its_own_error():
    class Conn:
        in_transaction = False

        def execute(self, sql):
            if sql == "COMMIT":
                raise sqlite3.OperationalError("database or disk is full")
            assert sql != "ROLLBACK"

    with pytest.raises(sqlite3.OperationalError, match="disk is full"):
        with store.transaction(Conn()):
            pass


def test_the_read_only_address_of_a_network_path():
    assert store.readonly_uri(PureWindowsPath(r"\\nas\share\a b\x.db")) == "file:////nas/share/a%20b/x.db?mode=ro"
    assert store.readonly_uri(PureWindowsPath(r"C:\a b\x.db")) == "file:///C:/a%20b/x.db?mode=ro"


def test_spaces_around_a_library_name_do_not_matter(tmp_path):
    data, _refs = _library(tmp_path)
    index_library(data, "  L ", FakeEngine(), "cpu")
    assert [lib.name for lib in list_libraries(data)] == ["L"]


# -- the command line -------------------------------------------------------------------------


def test_a_json_result_with_an_unusual_file_name_is_written(tmp_path):
    from posematch.__main__ import _write_json

    _write_json(str(tmp_path / "r.json"), {"path": BAD_NAME})
    assert json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))["path"] == BAD_NAME


def _bakeoff(tmp_path, *extra):
    from tools.bakeoff.cli import main

    make_fake_image(tmp_path / "in" / "q.png", 0)
    make_fake_image(tmp_path / "refs" / "r.png", 0)
    return main(["--inputs", str(tmp_path / "in"), "--refs", str(tmp_path / "refs"),
                 "--out", str(tmp_path / "out"), *extra])


@pytest.mark.parametrize("names,message", [(" , ", "names no engine"), ("fake,fake", "more than once")])
def test_bakeoff_refuses_a_bad_engine_list(tmp_path, capsys, names, message):
    assert _bakeoff(tmp_path, "--engines", names) == 2
    assert message in capsys.readouterr().err


def test_bakeoff_an_input_without_picks_is_not_a_pass(tmp_path, capsys):
    (tmp_path / "p.json").write_text(json.dumps({"q.png": []}), encoding="utf-8")
    assert _bakeoff(tmp_path, "--engines", "fake", "--picks", str(tmp_path / "p.json")) == 0
    assert "not checked" in capsys.readouterr().out
    html = "".join(p.read_text(encoding="utf-8") for p in (tmp_path / "out").rglob("*.html"))
    assert "No picks given for this input." in html and "All 0 picks" not in html


# -- cards, downloads, the worker -------------------------------------------------------------

TWO = [gpu.Card(0, "NVIDIA RTX 4090", "GPU-aaa", 1, 2), gpu.Card(1, "NVIDIA RTX 4090", "GPU-bbb", 3, 4)]


def test_two_cards_with_one_name():
    assert gpu.find_card("NVIDIA RTX 4090", TWO) is TWO[0]
    assert gpu.find_card("GPU-bbb", TWO) is TWO[1]
    with pytest.raises(gpu.GpuError):
        gpu.find_card("4090", TWO)  # part of a name still has to fit one card


def test_a_card_whose_memory_cannot_be_read_does_not_hide_the_others(monkeypatch):
    bad = "0, RTX A, GPU-aaa, [N/A], [N/A]"
    monkeypatch.setattr(gpu, "_nvidia_smi_csv", lambda: bad + "\n1, RTX B, GPU-bbb, 10, 20\n")
    assert [c.name for c in gpu.list_cards()] == ["RTX B"]
    monkeypatch.setattr(gpu, "_nvidia_smi_csv", lambda: bad)
    with pytest.raises(gpu.GpuError, match="RTX A"):
        gpu.list_cards()


def test_a_file_error_and_a_network_error_are_told_apart(tmp_path):
    class Resp:
        def __init__(self, exc):
            self.exc = exc

        def read(self, n):
            raise self.exc

    with pytest.raises(urllib.error.URLError):
        modelfiles._NetworkReader(Resp(ssl.SSLError("bad record mac"))).read(1)
    assert modelfiles._NetworkReader(io.BytesIO(b"ab")).read(1) == b"a"


def test_a_very_thin_image_has_no_person():
    from posematch.engine.rtmw3d import Rtmw3dEngine

    engine = Rtmw3dEngine.__new__(Rtmw3dEngine)  # no model: it must not be reached
    assert engine._detect(np.zeros((3000, 2, 3), dtype=np.uint8)) == []
    assert engine._detect(np.zeros((2, 3000, 3), dtype=np.uint8)) == []


def test_the_installers_pytorch_range():
    """torch.jit.load, which the NLF engine needs, is gone from PyTorch 2.16."""
    text = (Path(__file__).parents[1] / "install.bat").read_text(encoding="ascii")
    installs = [line for line in text.splitlines() if "-m pip install" in line and "torch>=" in line]
    assert installs and all('"torch>=2.9,<2.16"' in line for line in installs)


def test_bakeoff_counts_only_the_inputs_that_have_picks():
    from tools.bakeoff.evaluate import evaluate_picks

    row = {"skipped": None, "ranked": [{"path": "/r/r1.jpg"}]}
    ranking = {"/i/a.jpg": row, "/i/b.jpg": row}
    result = evaluate_picks(ranking, {"a.jpg": ["r1.jpg"], "b.jpg": []}, ref_paths=["/r/r1.jpg"])
    assert (result["passed"], result["passed_inputs"], result["total_inputs"]) == (True, 1, 1)
