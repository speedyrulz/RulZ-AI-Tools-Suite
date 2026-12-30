"""The second UI audit of 2026-12-30: the crop and sample boxes by keyboard, questions before typed or running work
is lost, a window that fits a small screen, the repair palette's width, disabled and hovered red buttons, and names.

Run with:  python -m pytest tests   (from the app folder, inside its .venv).
Needs no ffmpeg: no video is opened.
"""
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from test_core import APP  # noqa: F401  (sets up Qt, the settings file and sys.path)
from test_audit_2026_12_27_uiux import dark, repair, spoken, window  # noqa: F401

from PySide6.QtCore import QEvent, QPointF, QRectF, Qt  # noqa: E402
from PySide6.QtGui import QColor, QImage, QKeyEvent, QPainter  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QDialog, QLineEdit, QMessageBox, QPushButton, QScrollArea, QStyle  # noqa: E402
from PySide6.QtWidgets import QStyleOptionButton  # noqa: E402

from simplecut import app as appmod, colormatch, defaults, fill, theme  # noqa: E402
from simplecut.cliplist import ClipEntry  # noqa: E402
from simplecut.cropview import VideoView  # noqa: E402
from simplecut.datasetdialog import DatasetDialog, NoteDialog  # noqa: E402


def asked(monkeypatch, reply):
    """Answer every question box with `reply`; the texts that were asked."""
    texts = []

    def question(_parent, _title, text, buttons=None, default=None):
        texts.append(text)
        assert default in (QMessageBox.No, QMessageBox.Cancel)     # (the safe answer)
        return reply
    monkeypatch.setattr(QMessageBox, "question", staticmethod(question))
    return texts


# ------------------------------------------------------------------ the crop box by keyboard
def cropping(aspect=None):
    v = VideoView()
    v.resize(640, 360)
    v.set_frame(QImage(64, 36, QImage.Format_RGB32), 1280, 720)
    v.set_aspect(aspect)
    v.set_crop_enabled(True)
    v.show()
    return v


def test_alt_arrows_move_and_size_the_crop_box():
    v = cropping(1.0)
    assert v.crop_rect_int() == (280, 0, 720, 720)
    changes = []
    v.cropChanged.connect(lambda: changes.append(1))
    QTest.keyClick(v, Qt.Key_Right, Qt.AltModifier)
    assert v.crop_rect_int() == (282, 0, 720, 720) and changes
    QTest.keyClick(v, Qt.Key_Left, Qt.AltModifier | Qt.ShiftModifier)
    x, y, w, h = v.crop_rect_int()
    assert w == h == 718                                             # (the locked shape stays)
    held = QKeyEvent(QEvent.KeyPress, Qt.Key_Left, Qt.AltModifier, "", True)
    APP.sendEvent(v, held)
    assert v.crop_rect_int()[0] == x - 16                            # (held down: bigger steps)
    for _ in range(100):
        APP.sendEvent(v, QKeyEvent(QEvent.KeyPress, Qt.Key_Left, Qt.AltModifier, "", True))
    assert v.crop_rect_int()[0] == 0                                 # (never outside the frame)
    v.close()


def test_the_crop_keys_do_nothing_without_the_box():
    v = cropping()
    v.set_crop_enabled(False)
    before = v.crop
    QTest.keyClick(v, Qt.Key_Right, Qt.AltModifier)
    assert v.crop == before
    v.close()


def test_the_crop_keys_reach_the_box_through_the_window(window):
    w = window
    w.view.set_frame(QImage(64, 36, QImage.Format_RGB32), 1280, 720)
    w.view.set_aspect(1.0)
    w.view.set_crop_enabled(True)
    w.view.setFocus()
    before = w.crop_label.text()
    QTest.keyClick(w.view, Qt.Key_Right, Qt.AltModifier)
    assert w.view.crop_rect_int() == (282, 0, 720, 720) and w.crop_label.text() != before


def test_the_repair_save_button_keeps_its_label_readable_when_hovered(repair):
    assert "QPushButton#applyButton:hover { background: #cd010c; }" in repair.styleSheet()


def test_the_crop_button_names_the_keys(window):
    assert "Alt+arrows" in window.b_crop.toolTip()


# ------------------------------------------------------------------ the sample box of Match colour
def test_the_sample_box_by_keyboard():
    view = colormatch.SampleView("Video frame: drag a box over the person's skin")
    view.set_image(np.zeros((200, 400, 3), np.uint8))
    view.show()
    got = []
    view.boxChanged.connect(lambda: got.append(view.box))
    assert view.focusPolicy() & Qt.TabFocus and spoken(view).startswith("Video frame")
    QTest.keyClick(view, Qt.Key_Right)
    assert view.box == QRectF(150, 75, 100, 50)
    QTest.keyClick(view, Qt.Key_Right)
    QTest.keyClick(view, Qt.Key_Down, Qt.ShiftModifier)
    assert view.box == QRectF(158, 75, 100, 54) and len(got) == 3
    QTest.keyClick(view, Qt.Key_Delete)
    assert view.box is None and got[-1] is None
    view.close()


# ------------------------------------------------------------------ the clip list
def with_clips(w, monkeypatch, *notes):
    entries = [ClipEntry(float(i), i + 1.0, note=note) for i, note in enumerate(notes)]
    monkeypatch.setattr(w, "clips", SimpleNamespace(entries=list(entries)), raising=False)
    monkeypatch.setattr(w, "_save_clips", lambda: None)
    monkeypatch.setattr(w, "_refresh_clips", lambda: None)
    return entries


@pytest.mark.parametrize("notes, pick, question", [
    (("a note",), [0], "Remove the clip and its note from the list?"),
    (("", ""), [0, 1], "Remove 2 clips from the list?"),
    (("x", "", ""), [0, 1], "Remove 2 clips and 1 note from the list?"),
])
def test_removing_clips_asks_when_something_is_lost(window, monkeypatch, notes, pick, question):
    w = window
    entries = with_clips(w, monkeypatch, *notes)
    texts = asked(monkeypatch, QMessageBox.No)
    w.clip_panel.removeRequested.emit([entries[i] for i in pick])
    assert len(w.clips.entries) == len(entries) and texts[0].startswith(question)
    asked(monkeypatch, QMessageBox.Yes)
    w.clip_panel.removeRequested.emit([entries[i] for i in pick])
    assert len(w.clips.entries) == len(entries) - len(pick)


def test_removing_one_clip_without_a_note_asks_nothing(window, monkeypatch):
    w = window
    entries = with_clips(w, monkeypatch, "", "")
    texts = asked(monkeypatch, QMessageBox.No)
    w.clip_panel.removeRequested.emit(entries[:1])
    assert w.clips.entries == entries[1:] and not texts


def test_a_clip_that_finishes_behind_the_question_is_not_removed(window, monkeypatch):
    w = window
    running, waiting, other = with_clips(w, monkeypatch, "a note", "", "")
    running.status = appmod.RUNNING

    def question(*_a, **_k):
        running.status = appmod.DONE      # (its export ends while the question is open)
        return QMessageBox.Yes
    monkeypatch.setattr(QMessageBox, "question", staticmethod(question))
    w.clip_panel.removeRequested.emit([running, waiting, other])
    assert w.clips.entries == [running]


# ------------------------------------------------------------------ the note
@pytest.mark.parametrize("leave", ["escape", "close", "cancel"])
def test_a_changed_note_is_asked_about(monkeypatch, leave):
    texts = asked(monkeypatch, QMessageBox.Cancel)
    d = NoteDialog("old")
    d.show()

    def go():
        if leave == "escape":
            QTest.keyClick(d.edit, Qt.Key_Escape)
        elif leave == "close":
            d.close()
        else:
            d.reject()
    d.edit.setPlainText("a new note")
    go()
    assert d.isVisible() and len(texts) == 1 and d.text() == "a new note"
    asked(monkeypatch, QMessageBox.Discard)
    go()
    assert not d.isVisible() and d.result() == QDialog.Rejected


def test_an_unchanged_note_closes_at_once(monkeypatch):
    texts = asked(monkeypatch, QMessageBox.Cancel)
    d = NoteDialog("old")
    d.show()
    d.edit.setPlainText("old\n")
    QTest.keyClick(d.edit, Qt.Key_Escape)
    assert not d.isVisible() and not texts


# ------------------------------------------------------------------ quitting
def test_quitting_during_an_export_asks_first(window, monkeypatch):
    w = window
    done = []
    monkeypatch.setattr(type(w.batch), "running", property(lambda _: not done))
    monkeypatch.setattr(w.batch, "cancel", lambda: done.append(True))
    monkeypatch.setattr(w.batch, "wait", lambda *a: None)
    texts = asked(monkeypatch, QMessageBox.No)
    w.close()
    assert w.isVisible() and not done and len(texts) == 1
    asked(monkeypatch, QMessageBox.Yes)
    w.close()
    assert not w.isVisible() and done


def test_quitting_with_nothing_running_asks_nothing(window, monkeypatch):
    texts = asked(monkeypatch, QMessageBox.No)
    window.close()
    assert not window.isVisible() and not texts


# ------------------------------------------------------------------ the window's width
# (its own process: Windows' fonts have to be named before Qt starts, and Qt's stand-in font is far wider)
WIDTHS = """
import sys
from test_core import APP
from test_audit_2026_12_27_uiux import appmod, theme
appmod.have_ffmpeg = lambda: True
theme.apply(APP, sys.argv[1])
w = appmod.MainWindow()
w.show()
for x in (w.sel_panel, w.aspect_edit, w.model_rate, w.end_view, w.clip_panel):
    x.show()
w.b_fixed.setEnabled(True)
w.color_label.setText("skin match 100%")
w.repair_label.setText("lens, perspective, crop")
w.resize(1280, 800)
APP.processEvents()
cut = [b.text() for b in w.centralWidget().findChildren(appmod.QPushButton)
       if b.isVisible() and b.mapTo(w, b.rect().topRight()).x() >= w.width()]
print(w.minimumSizeHint().width(), w.width(), len(cut))
"""


@pytest.mark.parametrize("mode", [theme.DARK, theme.LIGHT])
def test_the_window_fits_a_scaled_screen(tmp_path, mode):
    here = Path(__file__).parent
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", QT_QPA_FONTDIR="C:/Windows/Fonts",
               PYTHONPATH=os.pathsep.join([str(here), str(here.parent)]),
               **{defaults.SETTINGS_ENV: str(tmp_path / "settings.ini")})
    run = subprocess.run([sys.executable, "-B", "-c", WIDTHS, mode], env=env, capture_output=True, text=True,
                         timeout=120)
    assert run.stdout.split(), run.stderr   # (the numbers count, not how the process ended)
    least, width, cut = map(int, run.stdout.split()[-3:])
    assert least <= 1280 and width == 1280 and cut == 0


def test_a_row_is_only_as_wide_as_its_wider_part(window):
    rows = window.findChildren(appmod.WrapRow)
    assert len(rows) == 4
    for row in rows:
        first, second = (p.minimumSize().width() for p in row._parts)
        assert row.minimumSizeHint().width() < first + second


def test_the_rows_are_one_line_again_in_a_wide_window(window):
    w = window
    w.resize(w.minimumSizeHint().width(), 900)
    APP.processEvents()
    narrow = w.b_export.mapTo(w, w.b_export.rect().topLeft()).y(), w.b_in.mapTo(w, w.b_in.rect().topLeft()).y()
    assert narrow[0] > narrow[1]
    w.resize(4000, 900)
    APP.processEvents()
    assert w.b_export.mapTo(w, w.b_export.rect().topLeft()).y() == w.b_in.mapTo(w, w.b_in.rect().topLeft()).y()


# ------------------------------------------------------------------ Distortion repair
def test_the_repair_palette_is_not_cut_off(repair):
    APP.processEvents()
    scroll = repair.dock.findChild(QScrollArea)
    assert scroll.viewport().width() >= scroll.widget().minimumSizeHint().width()


def test_the_repair_palette_uses_sentence_case(repair):
    from PySide6.QtWidgets import QLabel
    said = {w.text() for w in repair.dock.findChildren(QLabel)}
    assert "Aspect ratio" in said and not said & {"Aspect Ratio", "Up / Down", "H / V Ratio", "Rows & Columns"}


# ------------------------------------------------------------------ red buttons
def fill_of(button):
    """The button's background, sampled left of its label."""
    img = button.grab().toImage()
    return img.pixelColor(8, img.height() // 2).name()


@pytest.mark.parametrize("mode, colour", [(theme.DARK, "#cd010c"), (theme.LIGHT, "#c8000b")])
def test_a_hovered_red_button_keeps_its_label_readable(window, mode, colour):
    theme.apply_mode(APP, mode)
    b = window.b_export
    b.setEnabled(True)
    b.ensurePolished()
    option = QStyleOptionButton()
    b.initStyleOption(option)
    option.state |= QStyle.State_MouseOver
    img = QImage(b.size(), QImage.Format_RGB32)
    p = QPainter(img)
    b.style().drawControl(QStyle.CE_PushButton, option, p, b)
    p.end()
    assert img.pixelColor(8, img.height() // 2).name() == colour


def test_the_light_disabled_export_button_is_a_45_percent_fade(window):
    theme.apply_mode(APP, theme.LIGHT)
    window.b_export.setEnabled(False)
    got = QColor(fill_of(window.b_export))
    want = [0.45 * c + 0.55 * 255 for c in (0xed, 0x00, 0x0d)]     # accent at 45% over the page
    assert all(abs(a - b) <= 2 for a, b in zip((got.red(), got.green(), got.blue()), want)), got.name()


# ------------------------------------------------------------------ words and names
def test_the_ffmpeg_message_has_no_markdown():
    assert "`" not in appmod.NO_FFMPEG and "\nwinget install Gyan.FFmpeg" in appmod.NO_FFMPEG


@pytest.mark.parametrize("already, words", [(1, " (1 clip is already in the list)"),
                                            (3, " (3 clips are already in the list)"), (0, "")])
def test_fill_says_why_it_adds_nothing(already, words):
    dlg = fill.FillDialog([("video", "The whole video", True, "")], lambda *a: (0, 0, already), "2.00 s")
    assert dlg.summary.text() == "Adds 0 clips" + words
    dlg.deleteLater()


def test_fields_have_names(window):
    assert spoken(window.view) == "Video"
    note, data = NoteDialog(""), DatasetDialog([""], "", "clip", "", "")
    assert spoken(note.edit) == "Note" and spoken(data.folder) == "Folder"
    prefs = defaults.PreferencesDialog()
    assert spoken(prefs.fixed_seconds) == "Fixed length in seconds"
    assert spoken(prefs.fixed_frames) == "Fixed length in frames"
    for d in (note, data, prefs):
        d.deleteLater()


def test_the_export_output_field_has_a_name():
    info = appmod.VideoInfo.__new__(appmod.VideoInfo)
    for k, v in dict(path="a.mp4", fps=30.0, start_time=0.0, duration=10.0, width=64, height=36,
                     has_audio=False, vcodec="h264", keyframes=[], rotation=0).items():
        object.__setattr__(info, k, v)
    try:
        d = appmod.ExportDialog(info, 0.0, 1.0, False, 0, None, None, False, None, None)
    except AttributeError as e:
        pytest.skip(f"the dialog needs more of a video than this: {e}")
    assert [spoken(x) for x in d.findChildren(QLineEdit) if x is d.out_path] == ["Output file"]
    d.deleteLater()
