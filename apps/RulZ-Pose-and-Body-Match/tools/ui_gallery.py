"""Render every widget variant and the empty window, offscreen, in both themes.

Writes _local/ui-gallery-dark.png, _local/ui-gallery-light.png, _local/ui-window-dark.png and
_local/ui-window-light.png, and a filled window folded and with the search options unfolded
(ui-flow-*.png, ui-flow-options-*.png; the _local folder is git-ignored). Run from the repo root:
    python tools/ui_gallery.py
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# The offscreen platform finds no fonts by itself on Windows; point it at the system fonts.
if os.path.isdir(r"C:\Windows\Fonts"):
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PySide6.QtWidgets import QApplication, QGridLayout, QHBoxLayout, QVBoxLayout, QWidget  # noqa: E402

from posematch.ui import theme, widgets as w  # noqa: E402
from posematch.ui.main_window import MainWindow  # noqa: E402
from posematch.ui.settings import Settings  # noqa: E402

OUT = ROOT / "_local"


def row(title: str, *items: QWidget) -> QWidget:
    box = QWidget()
    lay = QHBoxLayout(box)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(12)
    label = w.Label(title, "caption", "faint")
    label.setFixedWidth(110)
    lay.addWidget(label)
    for item in items:
        lay.addWidget(item)
    lay.addStretch(1)
    return box


def build_gallery() -> QWidget:
    page = QWidget()
    page.setAutoFillBackground(True)
    col = QVBoxLayout(page)
    col.setContentsMargins(24, 24, 24, 24)
    col.setSpacing(14)
    col.addWidget(w.SectionHeader("Widget gallery", "settings"))

    for size in w.SIZES:
        buttons = [w.Button(f"{v.capitalize()}", v, size, icon="play" if v == "primary" else None) for v in w.VARIANTS]
        disabled = w.Button("Disabled", "primary", size)
        disabled.setEnabled(False)
        disabled_secondary = w.Button("Disabled", "secondary", size, icon="save")
        disabled_secondary.setEnabled(False)
        col.addWidget(row(f"Button {size}", *buttons, disabled, disabled_secondary))

    icons = [w.IconButton(n, n) for n in ("search", "settings", "sun", "moon", "power", "x", "copy", "trash-2")]
    off = w.IconButton("save", "Save")
    off.setEnabled(False)
    col.addWidget(row("IconButton", *icons, off))
    col.addWidget(row("IconButton sm", w.IconButton("refresh-cw", "Refresh", "sm"), w.IconButton("external-link", "Open", "sm")))

    col.addWidget(row("Badge", *[w.Badge(f"{t.capitalize()} tone", t) for t in w.TONES]))
    col.addWidget(row("Badge status", w.Badge("Loaded", "ok"), w.Badge("Not loaded", "neutral", "cpu"), w.Badge("Out of memory", "danger"), w.Badge("Slow card", "warn")))

    picked = w.Chip("Picked", 12)
    picked.setChecked(True)
    off_chip = w.Chip("Not picked", 3)
    plain = w.Chip("No count")
    highlight = w.Chip("Highlight", 2, highlight=True)
    disabled_chip = w.Chip("Disabled", 1)
    disabled_chip.setEnabled(False)
    col.addWidget(row("Chip", picked, off_chip, plain, highlight, disabled_chip))

    sw_on, sw_off, sw_dis = w.Switch("On", True), w.Switch("Off", False), w.Switch("Disabled", True)
    sw_dis.setEnabled(False)
    cb_on = w.Checkbox("Include subfolders", "Looks inside every folder", True)
    cb_off = w.Checkbox("Match mirrored poses", checked=False)
    cb_dis = w.Checkbox("Disabled", checked=True)
    cb_dis.setEnabled(False)
    col.addWidget(row("Switch", sw_on, sw_off, sw_dis, cb_on, cb_off, cb_dis))

    bars = QGridLayout()
    bars.setHorizontalSpacing(12)
    for i, (label, value, percent) in enumerate((
        ("thin 0%", 0.0, False), ("thin 40%", 0.4, False), ("thin 2% min", 0.005, False), ("thin unknown", None, False),
        ("percent 0%", 0.0, True), ("percent 35%", 0.35, True), ("percent 100%", 1.0, True), ("percent unknown", None, True),
    )):
        bars.addWidget(w.Label(label, "caption", "faint"), i, 0)
        bar = w.ProgressBar(value, with_percent=percent)
        bar.setMinimumWidth(380)
        bars.addWidget(bar, i, 1)
    holder = QWidget()
    holder.setLayout(bars)
    col.addWidget(holder)

    zones = QHBoxLayout()
    idle = w.DropZone("Drop an image here", "or browse, or paste")
    idle.setFixedSize(300, 130)
    over = w.DropZone("Drop an image here", "dragging over")
    over.setFixedSize(300, 130)
    over.setDragOver(True)
    zones.addWidget(idle)
    zones.addWidget(over)
    zones.addStretch(1)
    zone_holder = QWidget()
    zone_holder.setLayout(zones)
    col.addWidget(zone_holder)

    page.resize(980, page.sizeHint().height())
    return page


def render(app: QApplication, mode: str) -> None:
    theme.apply(app, mode)
    gallery = build_gallery()
    gallery.show()
    app.processEvents()
    gallery.grab().save(str(OUT / f"ui-gallery-{mode}.png"))
    gallery.close()

    with tempfile.TemporaryDirectory() as tmp:
        window = MainWindow(Path(tmp), Settings(), mode=mode)
        window.show()
        app.processEvents()
        window.grab().save(str(OUT / f"ui-window-{mode}.png"))
        window.close()


def _pump(app: QApplication, predicate, timeout: float = 30.0) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        app.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    raise RuntimeError("timed out waiting for the window")


def render_flow(app: QApplication, mode: str) -> None:
    """A filled window: a fake-engine library analysed and one search done (fake images only)."""
    from posematch.engine.fake import FakeEngine, make_fake_image
    from posematch.engine.runner import InProcessRunner

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        refs = root / "refs"
        for i, yaw in enumerate(range(-80, 81, 20)):
            make_fake_image(refs / f"pose_{i:02d}_{yaw}.png", yaw, raised_arm=(i % 3 == 0))
        make_fake_image(refs / "nobody.png", 0, no_person=True)
        query = make_fake_image(root / "query.png", 30)

        def factory(name, dev, idle_s):
            return InProcessRunner(FakeEngine(), dev)

        window = MainWindow(root / "data", Settings(engine="fake", device="cpu"), engine="fake", device="cpu", mode=mode, runner_factory=factory)
        try:
            window.resize(1280, 800)
            window.show()
            app.processEvents()
            panel = window.library_panel
            panel.open_new_dialog()
            dialog = panel.dialog
            dialog.name_edit.setText("Poses")
            dialog.add_path(refs)
            dialog.create_button.click()
            _pump(app, lambda: panel.current_library() == "Poses")
            panel.analyse_button.click()
            _pump(app, lambda: not panel._running and panel.summary.isVisible())
            window.input_panel.use_path(str(query))
            _pump(app, lambda: window.results.model.rowCount() > 0)
            for _ in range(60):  # let thumbnails and the badge settle
                app.processEvents()
                time.sleep(0.01)
            window.grab().save(str(OUT / f"ui-flow-{mode}.png"))
            window.controls.search.set_expanded(True)
            for _ in range(20):
                app.processEvents()
                time.sleep(0.01)
            window.grab().save(str(OUT / f"ui-flow-options-{mode}.png"))
        finally:
            window.close()


def main() -> int:
    OUT.mkdir(exist_ok=True)
    app = QApplication.instance() or QApplication(sys.argv[:1])
    for mode in theme.MODES:
        render(app, mode)
        render_flow(app, mode)
    for name in ("ui-gallery-dark", "ui-gallery-light", "ui-window-dark", "ui-window-light", "ui-flow-dark", "ui-flow-light",
                 "ui-flow-options-dark", "ui-flow-options-light"):
        print(OUT / f"{name}.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
