import numpy as np
import pytest
from PIL import Image

from posematch.imageio import SUPPORTED_EXTENSIONS, ImageReadError, load_image, scan_images


def test_png_and_jpeg_round_trip(tmp_path):
    arr = np.zeros((20, 30, 3), dtype=np.uint8)
    arr[:, :, 0] = 200
    Image.fromarray(arr).save(tmp_path / "a.png")
    Image.fromarray(arr).save(tmp_path / "b.JPG")
    for name in ("a.png", "b.JPG"):
        out = load_image(tmp_path / name)
        assert out.dtype == np.uint8 and out.shape == (20, 30, 3)
    assert np.array_equal(load_image(tmp_path / "a.png"), arr)


def test_exif_orientation_applied(tmp_path):
    img = Image.new("RGB", (40, 20), (10, 20, 30))
    exif = Image.Exif()
    exif[0x0112] = 6
    img.save(tmp_path / "r.jpg", exif=exif)
    assert load_image(tmp_path / "r.jpg").shape == (40, 20, 3)


def test_rgba_and_palette_become_rgb(tmp_path):
    Image.new("RGBA", (8, 6), (255, 0, 0, 128)).save(tmp_path / "rgba.png")
    Image.new("P", (8, 6)).save(tmp_path / "pal.png")
    Image.new("L", (8, 6), 7).save(tmp_path / "grey.png")
    for name in ("rgba.png", "pal.png", "grey.png"):
        out = load_image(tmp_path / name)
        assert out.shape == (6, 8, 3) and out.dtype == np.uint8


def test_text_file_raises(tmp_path):
    p = tmp_path / "fake.jpg"
    p.write_text("not an image")
    with pytest.raises(ImageReadError):
        load_image(p)
    with pytest.raises(ImageReadError):
        load_image(tmp_path / "missing.png")


def test_scan_images(tmp_path):
    (tmp_path / "sub").mkdir()
    for n in ("b.png", "a.JPG", "notes.txt", "sub/c.webp", "sub/d.doc"):
        (tmp_path / n).write_bytes(b"x")
    found = scan_images(tmp_path)
    assert [p.name for p in found] == ["a.JPG", "b.png", "c.webp"]
    assert all(p.is_absolute() for p in found)
    assert [p.name for p in scan_images(tmp_path, recursive=False)] == ["a.JPG", "b.png"]
    assert ".heic" in SUPPORTED_EXTENSIONS
