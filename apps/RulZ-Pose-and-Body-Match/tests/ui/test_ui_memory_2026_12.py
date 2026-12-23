"""Less memory in the window with the same results (0.3.6)."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage

from posematch.engine.fake import make_fake_image
from posematch.library.rank import GroupEntry, RankResult
from posematch.ui import input_panel
from posematch.ui.handover import to_qimage
from posematch.ui.results import ResultsPanel

from qtutil import pump, settle
from test_ui_flow import (  # noqa: F401 - fixtures
    _mirrored_entry, _open, build, ready, reference_folder, search, windows,
)


def _pixels(image: QImage) -> np.ndarray:
    assert image.format() == QImage.Format.Format_RGB888
    lines = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.bytesPerLine())
    return lines[:, :3 * image.width()].reshape(image.height(), image.width(), 3).copy()


@pytest.mark.parametrize("w, h", [
    (2049, 5), (2060, 501), (2051, 1900), (1000, 2048), (2500, 1599), (2500, 1601), (3001, 2003), (350, 12001),
])
def test_a_preview_has_the_pixels_of_a_plain_smooth_scaling(tmp_path, w, h):
    """Qt scales RGB888 below 2**20 pixels in another way than 32-bit pictures: the preview must be the
    RGB888 result at every size."""
    small = np.random.default_rng(w).integers(0, 256, (h // 9 + 1, w // 9 + 1, 3), np.uint8)
    rgb = np.ascontiguousarray(np.kron(small, np.ones((9, 9, 1), np.uint8))[:h, :w])
    path = tmp_path / "p.png"
    Image.fromarray(rgb).save(path, compress_level=1)
    wanted = QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888)
    if max(w, h) > input_panel.PREVIEW_MAX:
        wanted = wanted.scaled(input_panel.PREVIEW_MAX, input_panel.PREVIEW_MAX,
                               Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
    got, width, height = input_panel.decode_preview(str(path))
    assert (width, height) == (w, h)
    np.testing.assert_array_equal(_pixels(got), _pixels(wanted))


def test_a_flipped_view_becomes_a_picture_of_its_own():
    rgb = np.random.default_rng(1).integers(0, 256, (7, 5, 3), np.uint8)  # 15 bytes a row: padded
    image = to_qimage(rgb[:, ::-1])
    wanted = rgb[:, ::-1].copy()
    rgb[:] = 0
    np.testing.assert_array_equal(_pixels(image), wanted)


def _grouped(n: int) -> RankResult:
    result = RankResult("L", "fake-v1", {}, n, 0, 0.0)
    if n:
        result.groups["unreadable"] = [GroupEntry(f"img{i}.png", f"img{i}.png", f"error {i}") for i in range(n)]
    return result


def test_the_group_table_is_emptied_with_its_results_and_filled_again(qapp):
    panel = ResultsPanel()
    panel.show()
    table = panel.group_table
    panel.set_result(_grouped(5))
    panel.select_group("unreadable")
    assert table.rowCount() == 5
    panel.clear()
    assert table.rowCount() == 0
    panel.set_result(_grouped(5))  # equal entries: must not count as "already shown"
    panel.select_group("unreadable")
    assert table.rowCount() == 5 and table.item(4, 2).text() == "error 4"
    panel.set_result(_grouped(0))  # the group is gone
    assert table.rowCount() == 0


def test_the_flipped_copy_waits_for_the_reference_picture(qapp, tmp_path, ready, monkeypatch):  # noqa: F811
    """Both decode the same whole photo: one after the other, not at once."""
    window = ready
    search(qapp, window, make_fake_image(tmp_path / "query.png", 30))
    asked = []
    monkeypatch.setattr(window.flipped_copies, "request",
                        lambda path: asked.append((path, window.compare._reference_loading,
                                                   window.compare._reference_jobs._job)))
    entry = _mirrored_entry(window)
    compare = _open(qapp, window, entry)
    pump(qapp, lambda: asked, what="the flipped copy to be asked for")
    settle(qapp, 0.2)
    assert asked == [(entry.path, False, None)] and compare.reference_view.hasImage()
    # opened again, the kept picture is shown at once and nothing is waited for
    asked.clear()
    _open(qapp, window, entry)
    assert [path for path, _loading, _job in asked] == [entry.path]


def test_an_unreadable_reference_still_asks_for_the_flipped_copy(qapp, tmp_path, ready, monkeypatch):  # noqa: F811
    window = ready
    search(qapp, window, make_fake_image(tmp_path / "query.png", 30))
    asked = []
    monkeypatch.setattr(window.flipped_copies, "request", asked.append)
    entry = _mirrored_entry(window)

    def fail(_path):
        raise OSError("gone")

    monkeypatch.setattr(input_panel, "decode_preview", fail)
    _open(qapp, window, entry)
    pump(qapp, lambda: asked, what="the flipped copy to be asked for")
    assert asked == [entry.path]  # it reports the failure in its own words
