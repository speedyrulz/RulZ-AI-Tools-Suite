"""Less memory with the same results (0.3.6): loading a picture, the batch scorer, the JSON file."""

from __future__ import annotations

import json
import tracemalloc

import numpy as np
import pytest
from PIL import Image, ImageOps

from posematch import __main__ as cli
from posematch.contract import ScoreWeights
from posematch.engine import registry
from posematch.engine.fake import FakeEngine, facing_camera_person, make_fake_image
from posematch.library import rank as rank_module
from posematch.imageio import load_image
from posematch.scoring import batch, compare_batch, facing_batch, score_batch, weigh_batch

RNG = np.random.default_rng(6)


def _pixels(h: int, w: int, bands: int) -> np.ndarray:
    shape = (h, w) if bands == 1 else (h, w, bands)
    return RNG.integers(0, 256, shape, np.uint8)


def _as_before(path) -> np.ndarray:
    """The picture turned, composited and converted as a whole."""
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
            rgba = img.convert("RGBA")
            img = Image.alpha_composite(Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba)
        return np.asarray(img.convert("RGB"))


@pytest.mark.parametrize("orientation", range(1, 9))
@pytest.mark.parametrize("size", [(1, 1), (300, 127), (129, 257), (3, 128)])
def test_a_picture_loaded_in_strips_is_the_whole_picture(tmp_path, orientation, size):
    h, w = size
    exif = Image.Exif()
    exif[0x0112] = orientation
    rgb = Image.fromarray(_pixels(h, w, 3))
    pictures = {
        "rgb": (rgb, {}), "rgba": (Image.fromarray(_pixels(h, w, 4), "RGBA"), {}),
        "grey": (Image.fromarray(_pixels(h, w, 1)), {}),
        "grey_key": (Image.fromarray(_pixels(h, w, 1)), {"transparency": 7}),
        "palette": (rgb.quantize(16), {}),
        "palette_key": (rgb.quantize(16), {"transparency": bytes(range(0, 256, 16))}),
    }
    for name, (img, extra) in pictures.items():
        path = tmp_path / f"{name}.png"
        img.save(path, exif=exif, **extra)
        got = load_image(path)
        assert got.dtype == np.uint8 and np.array_equal(got, _as_before(path)), name
        assert got.flags.writeable and got.flags.c_contiguous, name  # NLF needs no copy of its own


def test_loading_makes_no_second_array_of_the_picture(tmp_path):
    path = tmp_path / "turned.png"
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.fromarray(_pixels(1200, 1600, 4), "RGBA").save(path, exif=exif, compress_level=0)
    load_image(path)  # imports and caches first
    tracemalloc.start()
    try:
        rgb = load_image(path)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert rgb.shape == (1600, 1200, 3)
    # The array and one strip; Pillow's own picture is not counted. Before, more than two arrays.
    assert peak < 1.6 * rgb.nbytes


def _batch(n: int):
    rng = np.random.default_rng(3)
    query = facing_camera_person()
    joints = query.joints3d + rng.normal(0.0, 0.25, (n, 17, 3))
    joints[n // 2] = 0.0  # no torso: not enough of the body
    return query, joints, rng.uniform(0.2, 1.0, (n, 17)).astype(np.float32)


@pytest.mark.parametrize("mirror", [True, False])
@pytest.mark.parametrize("n", [1, 4, 5, 13])
def test_chunks_change_no_score(monkeypatch, mirror, n):
    query, joints, conf = _batch(n)
    whole = score_batch(query, joints, conf, allow_mirror=mirror)
    faces = facing_batch(joints, conf)
    monkeypatch.setattr(batch, "_CHUNK", 4)
    for got, wanted in ((score_batch(query, joints, conf, allow_mirror=mirror), whole),
                        (facing_batch(joints, conf), faces)):
        for name, value in vars(wanted).items():
            other = getattr(got, name)
            assert other.dtype == value.dtype and other.shape == value.shape, name
            assert other.tobytes() == value.tobytes(), name


def test_the_totals_are_the_same_without_the_limbs():
    query, joints, conf = _batch(9)
    weights = ScoreWeights(0.4, 0.6, "product")
    whole = score_batch(query, joints, conf, weights)
    compared = compare_batch(query, joints, conf, limbs=False)
    assert all(values.ndim == 1 for values in compared.rows.values())
    slim = weigh_batch(compared, weights)
    for name, value in vars(whole).items():
        if name.startswith("limb_"):
            assert getattr(slim, name) is None
        else:
            assert getattr(slim, name).tobytes() == value.tobytes(), name
    with pytest.raises(ValueError, match="without the limbs"):
        slim.pair_score(0)


def test_the_json_file_is_written_in_pieces_and_reads_the_same(tmp_path):
    payload = {"rows": [{"path": f"C:/bilder/bär {i}.jpg", "total": i / 7, "x": None} for i in range(9000)]}
    target = tmp_path / "r.json"
    cli._write_json(str(target), {"small": 1})
    tracemalloc.start()
    try:
        cli._write_json(str(target), payload)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    wanted = json.dumps(payload, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    assert target.read_bytes() == wanted.encode("utf-8")
    assert peak < len(wanted) / 2


def test_a_bad_name_far_into_the_json_file_starts_it_again(tmp_path):
    payload = {"rows": [f"bär {i}" for i in range(20000)] + ["half \ud800"]}
    target = tmp_path / "r.json"
    cli._write_json(str(target), payload)
    assert target.read_bytes() == (json.dumps(payload, indent=2) + "\n").encode("ascii")
    with pytest.raises(ValueError):
        cli._write_json(str(target), {"x": float("nan")})
    assert json.loads(target.read_text("ascii")) == payload  # untouched
    assert [p.name for p in tmp_path.iterdir()] == ["r.json"]


def test_rank_ends_the_engine_before_it_ranks(tmp_path, capsys, monkeypatch):
    order = []

    class Closing(FakeEngine):
        def unload(self):
            order.append("engine ended")
            super().unload()

    monkeypatch.setitem(registry.ENGINE_FACTORIES, "closing", Closing)
    make_fake_image(tmp_path / "refs" / "a.png", 0)
    query = make_fake_image(tmp_path / "q.png", 10)
    data = ["--data-dir", str(tmp_path / "data")]
    assert cli.main([*data, "library", "add", "L", str(tmp_path / "refs")]) == 0
    assert cli.main([*data, "index", "L", "--engine", "closing", "--in-process"]) == 0
    real = rank_module.rank_library
    monkeypatch.setattr(cli, "rank_library", lambda *a, **k: (order.append("ranked"), real(*a, **k))[1])
    order.clear()
    assert cli.main([*data, "rank", str(query), "--library", "L", "--engine", "closing", "--in-process"]) == 0
    assert order[0] == "engine ended" and order.count("ranked") == 1
    assert "ranked: 1" in capsys.readouterr().out
