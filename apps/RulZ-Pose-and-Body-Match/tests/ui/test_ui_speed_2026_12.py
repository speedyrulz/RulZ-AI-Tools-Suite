"""Speed audit of 2026-12 (0.3.3): picking many files and pasting a photo do not hold up the window."""

from __future__ import annotations

from PySide6.QtGui import QColor, QImage

from posematch.ui import inputs
from posematch.ui.dialogs import LibraryDialog


def test_adding_many_files_reads_the_list_once(qapp, tmp_path, monkeypatch):
    files = [tmp_path / f"i{n}.png" for n in range(30)]
    for f in files:
        f.write_bytes(b"x")
    bad = tmp_path / "notes.txt"
    bad.write_text("x")
    dialog = LibraryDialog(tmp_path / "data")
    dialog.add_path(files[3])
    reads = []
    real = dialog.paths
    monkeypatch.setattr(dialog, "paths", lambda: reads.append(1) or real())
    dialog.add_files([str(f) for f in [*files, bad, files[0]]])
    assert len(reads) == 1
    # each once, the one that was there first, then the order they were picked in
    assert real() == [str(f) for f in [files[3], *files[:3], *files[4:]]]
    assert "notes.txt" in dialog.error_label.text()
    dialog.deleteLater()


def test_a_pasted_image_keeps_every_pixel(qapp, tmp_path):
    image = QImage(64, 48, QImage.Format.Format_ARGB32)
    for x in range(64):
        for y in range(48):
            image.setPixelColor(x, y, QColor(x * 4, y * 5, (x * y) % 256, 255 - x))
    saved = QImage(str(inputs.save_pasted_image(image, tmp_path)))
    assert saved.convertToFormat(image.format()) == image
