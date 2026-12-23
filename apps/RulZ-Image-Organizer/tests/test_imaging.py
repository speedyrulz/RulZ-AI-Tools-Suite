import numpy as np
import pytest
from PIL import Image, JpegImagePlugin

from rulz import imaging


def test_16bit_gray_png_is_scaled_not_clipped(tmp_path):
    a = np.full((40, 60), 32768, np.uint16)
    a[:, :20] = 0
    path = tmp_path / "deep.png"
    Image.fromarray(a).save(path)
    with Image.open(path) as im:
        assert im.mode in imaging._HIGH_DEPTH
    li = imaging.load(str(path), 1600)
    px = np.asarray(li.image)
    assert li.image.mode == "RGB"
    assert px[0, 0].tolist() == [0, 0, 0]
    assert 120 <= px[0, 50, 0] <= 135  # mid-gray, not white


def test_float_tiff_in_0_1_range(tmp_path):
    a = np.full((30, 30), 0.5, np.float32)
    path = tmp_path / "float.tif"
    Image.fromarray(a, "F").save(path)
    px = np.asarray(imaging.load(str(path), 1600).image)
    assert 120 <= px[0, 0, 0] <= 135


def test_8bit_values_in_wide_mode_untouched():
    im = Image.fromarray(np.full((10, 10), 200, np.int32), "I")
    assert np.asarray(imaging._to_8bit(im))[0, 0, 0] == 200


def test_mpo_uses_jpeg_draft(tmp_path, monkeypatch):
    path = tmp_path / "phone.mpo"
    frames = [Image.new("RGB", (3200, 2400), (200, 30, 30)), Image.new("RGB", (3200, 2400), (30, 200, 30))]
    try:
        frames[0].save(path, "MPO", save_all=True, append_images=frames[1:])
    except (KeyError, ValueError, OSError):
        pytest.skip("this Pillow can't write MPO")
    drafts = []
    real = JpegImagePlugin.JpegImageFile.draft

    def draft(self, mode, size):
        drafts.append(self.format)
        return real(self, mode, size)

    monkeypatch.setattr(JpegImagePlugin.JpegImageFile, "draft", draft)
    li = imaging.load(str(path), 800)
    assert drafts[:1] == ["MPO"]
    assert max(li.image.size) == 800
    assert li.full_size == (3200, 2400)
    assert li.image.getpixel((10, 10))[0] > 150  # first frame


@pytest.mark.parametrize("size, decoded", [
    ((3000, 2000), (1500, 1000)), ((2400, 1600), (1200, 800)), ((2000, 3000), (1000, 1500)), ((2000, 1333), (1000, 667)), ((1999, 1333), (1999, 1333)),
    ((4000, 500), (1000, 125)), ((900, 600), (900, 600))])
def test_a_quick_decode_is_reduced_but_never_too_small(tmp_path, monkeypatch, size, decoded):
    path = tmp_path / "big.jpg"
    x = np.linspace(0, 255, size[0], dtype=np.uint8)
    Image.fromarray(np.dstack([np.broadcast_to(x, size[::-1])] * 3)).save(path, quality=92)
    seen, real = [], imaging._upright
    monkeypatch.setattr(imaging, "_upright", lambda im: (seen.append(im.size), real(im))[1])
    quick, usual = imaging.load(str(path), 1000, quick=True), imaging.load(str(path), 1000)
    assert seen[0] == decoded
    assert quick.image.size == usual.image.size and quick.full_size == usual.full_size == size
    assert max(quick.image.size) == min(1000, max(size))
    assert np.abs(np.asarray(quick.image, int) - np.asarray(usual.image, int)).mean() < 2


def test_only_a_picture_to_show_is_decoded_the_quick_way(tmp_path, monkeypatch):
    path = tmp_path / "big.jpg"
    Image.new("RGB", (2400, 1600)).save(path)
    asked, real = [], JpegImagePlugin.JpegImageFile.draft
    monkeypatch.setattr(JpegImagePlugin.JpegImageFile, "draft",
                        lambda self, mode, size: (asked.append(size), real(self, mode, size))[1])
    imaging.load(str(path), 1000)
    assert asked[0] == (1000, 1000)  # (Pillow asks again when it makes the picture smaller)
