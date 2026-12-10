"""Every widget variant builds and paints in both themes."""

import pytest
from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
from PySide6.QtGui import QDropEvent
from PySide6.QtWidgets import QWidget

from posematch.ui import theme
from posematch.ui import widgets as w

MODES = ["dark", "light"]


def _paints(widget: QWidget) -> None:
    widget.resize(widget.sizeHint().expandedTo(widget.minimumSize()))
    image = widget.grab().toImage()
    assert not image.isNull() and image.width() > 0 and image.height() > 0


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("variant", w.VARIANTS)
@pytest.mark.parametrize("size,height", [("sm", 32), ("md", 36), ("lg", 44)])
def test_button_variants_and_sizes(qapp, mode, variant, size, height):
    theme.apply(qapp, mode)
    for icon in (None, "play"):
        button = w.Button("Label", variant, size, icon=icon)
        assert button.height() == height
        assert button.variant() == variant
        _paints(button)
        button.setEnabled(False)
        _paints(button)
        assert (button.graphicsEffect() is not None) == (variant == "primary" and button.isEnabled())


def test_primary_glow_goes_when_disabled(qapp):
    button = w.Button("Go", "primary")
    assert button.graphicsEffect() is not None
    button.setEnabled(False)
    assert button.graphicsEffect() is None
    button.setEnabled(True)
    assert button.graphicsEffect() is not None


def test_button_rejects_unknown_variant_and_size(qapp):
    with pytest.raises(ValueError):
        w.Button("x", "huge")
    with pytest.raises(ValueError):
        w.Button("x", "primary", "xl")


@pytest.mark.parametrize("mode", MODES)
def test_icon_button(qapp, mode):
    theme.apply(qapp, mode)
    button = w.IconButton("power", "Unload now")
    assert (button.width(), button.height()) == (36, 36)
    assert button.toolTip() == "Unload now" == button.label()
    small = w.IconButton("x", "Close", "sm")
    assert small.width() == 32
    for b in (button, small):
        _paints(b)
        b.setEnabled(False)
        _paints(b)
    button.setIconName("sun")
    assert button.iconName() == "sun"


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("tone", w.TONES)
def test_badge_has_a_word_and_an_icon(qapp, mode, tone):
    theme.apply(qapp, mode)
    badge = w.Badge("Status", tone)
    assert badge.text() == "Status"
    assert badge.iconName() in theme.ICONS
    assert badge.height() == 24
    _paints(badge)
    custom = w.Badge("GPU", tone, "cpu")
    assert custom.iconName() == "cpu"
    with pytest.raises(ValueError):
        w.Badge("x", "purple")


@pytest.mark.parametrize("mode", MODES)
def test_chip_states(qapp, mode):
    theme.apply(qapp, mode)
    chip = w.Chip("All", 12)
    assert chip.height() == 32 and chip.count() == 12
    for checked in (False, True):
        chip.setChecked(checked)
        _paints(chip)
    highlighted = w.Chip("Updates", 2, highlight=True)
    _paints(highlighted)
    _paints(w.Chip("No count"))
    chip.setEnabled(False)
    _paints(chip)


@pytest.mark.parametrize("mode", MODES)
def test_switch_and_checkbox(qapp, mode):
    theme.apply(qapp, mode)
    switch = w.Switch("Match mirrored poses")
    assert (switch.width(), switch.height()) == (36, 20)
    assert not switch.isChecked()
    switch.click()
    assert switch.isChecked()
    for enabled in (True, False):
        switch.setEnabled(enabled)
        _paints(switch)
    box = w.Checkbox("Include subfolders", "Looks inside every folder", checked=True)
    assert box.isChecked() and box.hint()
    for enabled in (True, False):
        box.setEnabled(enabled)
        _paints(box)
    _paints(w.Checkbox("No hint"))


@pytest.mark.parametrize("mode", MODES)
def test_progress_bars(qapp, mode):
    theme.apply(qapp, mode)
    thin = w.ProgressBar(0.4)
    assert thin.height() == 6
    tall = w.ProgressBar(0.35, with_percent=True)
    assert 16 <= tall.height() <= 18
    assert tall.label() == "35%"
    for bar in (thin, tall, w.ProgressBar(None, with_percent=True), w.ProgressBar(0.0), w.ProgressBar(1.0, True)):
        bar.resize(300, bar.height())
        _paints(bar)
    tall.setLabel("240 of 1,900")
    assert tall.label() == "240 of 1,900"
    assert w.ProgressBar(5).value() == 1.0 and w.ProgressBar(-1).value() == 0.0


def test_indeterminate_bar_animates_only_while_visible(qapp):
    bar = w.ProgressBar(None)
    assert not bar._timer.isActive()
    bar.show()
    assert bar._timer.isActive()
    bar.setValue(0.5)
    assert not bar._timer.isActive()
    bar.setValue(None)
    assert bar._timer.isActive()
    bar.hide()
    assert not bar._timer.isActive()


@pytest.mark.parametrize("mode", MODES)
def test_drop_zone(qapp, mode, tmp_path):
    theme.apply(qapp, mode)
    zone = w.DropZone("Drop an image here", "or browse")
    zone.resize(300, 160)
    _paints(zone)
    zone.setDragOver(True)
    assert zone.dragOver()
    _paints(zone)
    got = []
    zone.filesDropped.connect(got.append)
    mime = QMimeData()
    target = tmp_path / "a.png"
    mime.setUrls([QUrl.fromLocalFile(str(target))])
    event = QDropEvent(QPointF(10, 10), Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    zone.dropEvent(event)
    assert got == [[str(target)]]
    assert not zone.dragOver()


def test_section_header_and_labels(qapp):
    header = w.SectionHeader("Input", "image")
    header.addAction(w.IconButton("x", "Clear", "sm"))
    assert header.title() == "Input"
    _paints(header)
    _paints(w.Label("Muted", "caption", "faint"))
    _paints(w.IconLabel("info"))
    _paints(w.BrandMark())


def test_labels_follow_the_theme(qapp):
    label = w.Label("Hello", "ui", "text")
    dark_sheet = label.styleSheet()
    theme.apply(qapp, "light")
    theme.retheme(label)
    assert label.styleSheet() != dark_sheet
    assert theme.qss(theme.COLOR_TOKENS["text"]["light"]) in label.styleSheet()


def test_ring_shows_for_keyboard_focus_only(qapp):
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QFocusEvent

    def focus(widget, event_type, reason):
        qapp.sendEvent(widget, QFocusEvent(event_type, reason))

    button = w.Button("x")
    assert not button._kbd_focus
    focus(button, QEvent.Type.FocusIn, Qt.FocusReason.MouseFocusReason)
    assert not button._kbd_focus
    focus(button, QEvent.Type.FocusOut, Qt.FocusReason.MouseFocusReason)
    focus(button, QEvent.Type.FocusIn, Qt.FocusReason.ActiveWindowFocusReason)
    assert not button._kbd_focus  # what a window does at startup
    focus(button, QEvent.Type.FocusOut, Qt.FocusReason.OtherFocusReason)
    focus(button, QEvent.Type.FocusIn, Qt.FocusReason.TabFocusReason)
    assert button._kbd_focus
    focus(button, QEvent.Type.FocusOut, Qt.FocusReason.TabFocusReason)
    assert not button._kbd_focus
    assert button.focusPolicy() == Qt.FocusPolicy.TabFocus
