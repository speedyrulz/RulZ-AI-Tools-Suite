"""The "Pose skeleton" entries: on a result, on the reference and on the input of the compare view.
The fake engine, the real window."""

from __future__ import annotations

import dataclasses
import os
import threading
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QPoint
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication, QFileDialog, QMenu

from posematch.engine.fake import make_fake_image
from posematch.imageio import load_image
from posematch.library.store import connect_readonly, load_people
from posematch.skeleton import draw_skeleton
from posematch.ui import handover, inputs
from qtutil import pump, settle
from test_ui_flow import analyse, create_library, search
from test_ui_flow import build, windows  # noqa: F401 - the fixtures, used by name

PLAIN = ["Copy pose skeleton", "Save pose skeleton to another folder…"]


@pytest.fixture
def ready(qapp, tmp_path, build):  # noqa: F811
    window = build()
    folder = tmp_path / "refs"
    for name, yaw in (("p30.png", 30), ("m60.png", -60), ("p90.png", 90)):
        make_fake_image(folder / name, yaw, raised_arm=True)
    create_library(qapp, window, folder)
    analyse(qapp, window)
    search(qapp, window, make_fake_image(tmp_path / "query.png", 30, raised_arm=True))
    pump(qapp, lambda: window.results.model.rowCount() > 0)
    return window


def entry_of(window, mirrored: bool = False):
    entry = window.results.model.entries()[0]
    return dataclasses.replace(entry, mirrored=mirrored)


def menu_of(window, entry) -> QMenu:
    menu = QMenu(window)
    window.results.context_menu_requested.emit(entry, menu)
    return menu


def skeleton_menu(menu: QMenu) -> QMenu:
    return next(a for a in menu.actions() if a.text() == "Pose skeleton").menu()


def texts(menu: QMenu) -> list[str]:
    return [a.text() for a in menu.actions() if not a.isSeparator()]


def act(menu: QMenu, start: str) -> None:
    next(a for a in menu.actions() if a.text().startswith(start)).trigger()


def noted(qapp, label, start: str) -> str:
    pump(qapp, lambda: label.text().startswith(start) or label.toolTip().startswith(start),
         what=f"the note {start!r}")
    return label.toolTip() or label.text()


def expected(window, entry, person: int = 0, flipped: bool = False) -> np.ndarray:
    conn = connect_readonly(window.data_dir)
    try:
        people = load_people(conn, entry.file_id, window.host.engine_id)
        width, height = conn.execute(
            "SELECT width, height FROM analyses WHERE file_id = ?", (entry.file_id,)).fetchone()
    finally:
        conn.close()
    return draw_skeleton(people[person], width, height, flipped=flipped)


def clipboard_pixels() -> np.ndarray:
    image = QGuiApplication.clipboard().image()
    image = image.convertToFormat(image.Format.Format_RGB888)
    lines = np.frombuffer(image.constBits(), np.uint8).reshape(image.height(), image.bytesPerLine())
    return lines[:, :image.width() * 3].reshape(image.height(), image.width(), 3).copy()


def test_the_submenu_of_a_result(qapp, ready, tmp_path):
    window = ready
    menu = menu_of(window, entry_of(window))
    assert texts(menu)[-1] == "Pose skeleton" and texts(menu)[0] == "Copy image"
    assert texts(skeleton_menu(menu)) == PLAIN
    window.settings.save_to_dir = str(tmp_path)
    assert texts(skeleton_menu(menu_of(window, entry_of(window)))) == [
        "Copy pose skeleton", f"Save pose skeleton to {tmp_path.name}", "Save pose skeleton to another folder…"]


def test_copy_puts_the_skeleton_of_the_first_person_on_the_clipboard(qapp, ready):
    window = ready
    entry = entry_of(window)
    act(skeleton_menu(menu_of(window, entry)), "Copy pose skeleton")
    noted(qapp, window.note, "Copied the pose skeleton")
    assert np.array_equal(clipboard_pixels(), expected(window, entry))
    assert not QGuiApplication.clipboard().mimeData().hasUrls()


def test_save_numbers_and_never_overwrites(qapp, ready, tmp_path):
    window = ready
    entry = entry_of(window)
    out = tmp_path / "out"
    out.mkdir()
    window.settings.save_to_dir = str(out)
    stem = Path(entry.path).stem
    (out / f"{stem}-pose.png").write_bytes(b"mine")
    for number in (2, 3):
        act(skeleton_menu(menu_of(window, entry)), "Save pose skeleton to out")
        assert noted(qapp, window.note, f"Saved as {stem}-pose-{number}.png").endswith("in out")
    assert (out / f"{stem}-pose.png").read_bytes() == b"mine"
    assert np.array_equal(load_image(out / f"{stem}-pose-2.png"), expected(window, entry))


def test_a_mirrored_match_offers_flipped_in_the_order_of_the_view(qapp, ready, tmp_path):
    window = ready
    entry = entry_of(window, mirrored=True)
    plain = PLAIN
    flipped = ["Copy flipped pose skeleton", "Save flipped pose skeleton to another folder…"]
    assert texts(skeleton_menu(menu_of(window, entry))) == plain + flipped
    menu = QMenu(window)
    window._fill_menu(menu, entry, True, window, window.show_note)
    assert texts(skeleton_menu(menu)) == flipped + plain
    act(skeleton_menu(menu), "Copy flipped pose skeleton")
    noted(qapp, window.note, "Copied the flipped pose skeleton")
    assert np.array_equal(clipboard_pixels(), expected(window, entry, flipped=True))
    window.settings.save_to_dir = str(tmp_path)
    act(skeleton_menu(menu_of(window, entry)), f"Save flipped pose skeleton to {tmp_path.name}")
    noted(qapp, window.note, f"Saved as {Path(entry.path).stem}-flipped-pose.png")


def test_another_folder_is_remembered(qapp, ready, tmp_path):
    window = ready
    entry = entry_of(window)
    out = tmp_path / "chosen"
    out.mkdir()
    act(skeleton_menu(menu_of(window, entry)), "Save pose skeleton to another folder")
    dialog = window.findChild(QFileDialog, "handover-folder-dialog")
    dialog.fileSelected.emit(str(out))
    noted(qapp, window.note, "Saved as")
    assert window.settings.save_to_dir == str(out)
    assert (out / f"{Path(entry.path).stem}-pose.png").is_file()
    dialog.close()


@pytest.mark.parametrize("gone", ["cleared", "library", "engine", "file row"])
def test_a_pose_that_is_gone_is_a_plain_message(qapp, ready, tmp_path, monkeypatch, gone):
    window = ready
    entry = entry_of(window)
    window.settings.save_to_dir = str(tmp_path)
    before = set(tmp_path.iterdir())
    menu = skeleton_menu(menu_of(window, entry))
    if gone == "cleared":
        window._clear_results()
        pump(qapp, lambda: not window.clearing)
    elif gone == "library":
        window.library_panel._remove_library("Poses")
        pump(qapp, lambda: not window.library_panel.removing)
    elif gone == "engine":
        monkeypatch.setattr(window.host, "engine_id", "other-v1")
    else:
        menu = skeleton_menu(menu_of(window, dataclasses.replace(entry, key="another file")))
    for start in ("Copy pose skeleton", f"Save pose skeleton to {tmp_path.name}"):
        window.note.setText("")
        window.note.setToolTip("")
        act(menu, start)
        noted(qapp, window.note, handover.POSE_GONE)
    assert set(tmp_path.iterdir()) - before <= {tmp_path / "data"}
    assert QGuiApplication.clipboard().image().isNull()


def test_no_joints_no_black_picture(qapp, ready, tmp_path, monkeypatch):
    window = ready
    real = handover.saved_pose

    def nobody(*args):
        person, width, height = real(*args)
        return dataclasses.replace(person, conf=np.zeros_like(person.conf)), width, height

    monkeypatch.setattr(handover, "saved_pose", nobody)
    window.settings.save_to_dir = str(tmp_path)
    entry = entry_of(window)
    for start in ("Copy pose skeleton", "Save pose skeleton to "):
        window.note.setToolTip("")
        window.note.setText("")
        act(skeleton_menu(menu_of(window, entry)), start)
        noted(qapp, window.note, handover.NO_BODY_POINTS)
    assert not list(tmp_path.glob("*-pose*"))


def test_a_half_written_file_is_removed(qapp, ready, tmp_path, monkeypatch):
    window = ready
    from PIL import Image

    def fails(self, fileobj, *args, **kwargs):
        fileobj.write(b"half")
        raise OSError(28, "No space left")

    monkeypatch.setattr(Image.Image, "save", fails)
    window.settings.save_to_dir = str(tmp_path)
    act(skeleton_menu(menu_of(window, entry_of(window))), "Save pose skeleton to ")
    noted(qapp, window.note, "Could not save the pose skeleton: No space left")
    assert not list(tmp_path.glob("*-pose*"))


def test_drawing_is_off_the_ui_thread_and_waited_for_at_close(qapp, ready, tmp_path, monkeypatch):
    window = ready
    release, threads = threading.Event(), []
    real = handover.draw_skeleton

    def slow(*args, **kwargs):
        threads.append(threading.current_thread())
        release.wait(10)
        return real(*args, **kwargs)

    monkeypatch.setattr(handover, "draw_skeleton", slow)
    window.settings.save_to_dir = str(tmp_path)
    entry = entry_of(window)
    act(skeleton_menu(menu_of(window, entry)), "Save pose skeleton to ")
    pump(qapp, lambda: bool(threads))
    assert threads[0] is not threading.current_thread()
    threading.Timer(0.2, release.set).start()
    window.close()
    assert (tmp_path / f"{Path(entry.path).stem}-pose.png").is_file()


# -- the compare view -------------------------------------------------------------------------
def test_the_compare_view_uses_the_person_picked_there(qapp, ready, monkeypatch):
    window = ready
    entry = window.results.model.entries()[0]
    window.open_compare(entry)
    compare = window.compare
    asked = []
    monkeypatch.setattr(handover, "saved_pose", lambda *a: asked.append(a) or (_ for _ in ()).throw(
        handover.HandoverError("asked")))
    monkeypatch.setattr(compare, "reference_pick", lambda: 1)
    menu = QMenu(compare)
    compare.context_menu_requested.emit(entry, False, menu)
    act(skeleton_menu(menu), "Copy pose skeleton")
    pump(qapp, lambda: compare.status_note.text() == "asked")
    assert asked[0][2:] == (entry.file_id, entry.key, 1)


def test_the_header_buttons_still_work(qapp, ready, tmp_path):
    window = ready
    window.switch_look(True)
    window.settings.save_to_dir = str(tmp_path)
    entry = window.results.model.entries()[0]
    window.open_compare(entry)
    compare = window.compare
    for kind, note in (("copy", "Copied the image"), ("save", "Saved as")):
        assert compare.hand_over(kind)
        noted(qapp, compare.status_note, note)
    assert not list(tmp_path.glob("*-pose*"))


def popped(qapp, view) -> QMenu | None:
    before = set(view.window().findChildren(QMenu))
    view.customContextMenuRequested.emit(QPoint(5, 5))
    qapp.processEvents()
    new = [m for m in view.window().findChildren(QMenu) if m not in before and m.isVisible()]
    return new[0] if new else None


def test_the_input_menu_is_the_real_person_never_flipped(qapp, ready, tmp_path):
    window = ready
    combo = window.controls.search.facing_combo
    combo.setCurrentIndex(combo.findData("back"))  # the ranking turns the person; the skeleton must not
    window.controls.search.part_switches["legs"].setChecked(False)
    settle(qapp, 0.3)
    window.open_compare(window.results.model.entries()[0])
    compare = window.compare
    menu = popped(qapp, compare.input_view)
    assert texts(menu) == PLAIN
    act(menu, "Copy pose skeleton")
    menu.close()
    noted(qapp, compare.status_note, "Copied the pose skeleton")
    analysis = window._analysis
    assert np.array_equal(
        clipboard_pixels(), draw_skeleton(analysis.people[0], analysis.width, analysis.height))
    window.settings.save_to_dir = str(tmp_path)
    menu = popped(qapp, compare.input_view)
    act(menu, "Save pose skeleton to ")
    menu.close()
    noted(qapp, compare.status_note, "Saved as query-pose.png")


def test_the_input_menu_takes_the_chosen_input_person(qapp, ready, tmp_path):
    window = ready
    search(qapp, window, make_fake_image(tmp_path / "two.png", 30, second_person=True))
    window._on_person_clicked(1)
    pump(qapp, lambda: window.results.model.rowCount() > 0)
    window.open_compare(window.results.model.entries()[0])
    menu = popped(qapp, window.compare.input_view)
    act(menu, "Copy pose skeleton")
    menu.close()
    noted(qapp, window.compare.status_note, "Copied the pose skeleton")
    a = window._analysis
    first, second = (draw_skeleton(p, a.width, a.height) for p in a.people)
    assert not np.array_equal(first, second)
    assert np.array_equal(clipboard_pixels(), second)


@pytest.mark.parametrize("pasted", [False, True])
def test_a_pasted_input_is_not_offered_the_apps_own_folder(qapp, ready, monkeypatch, pasted):
    window = ready
    starts = []
    monkeypatch.setattr(handover, "_ask_folder", lambda parent, title, start, *rest: starts.append(start))
    window.open_compare(window.results.model.entries()[0])
    compare = window.compare
    path = compare._ctx.input_path
    if pasted:
        folder = inputs.inputs_dir(window.data_dir)
        folder.mkdir(parents=True, exist_ok=True)
        path = str(folder / f"pasted-{os.getpid()}-1.png")
        Path(path).write_bytes(b"")
    menu = QMenu(window)
    window._fill_input_menu(path, compare._ctx.input_people[0], compare._ctx.input_size, menu)
    act(menu, "Save pose skeleton to another folder")
    assert (Path(starts[0]) == Path(path).parent) is not pasted
    assert starts[0]


def test_no_input_menu_on_an_empty_compare_view(qapp, ready):
    window = ready
    window.open_compare(window.results.model.entries()[0])
    window.compare.clear()
    assert popped(qapp, window.compare.input_view) is None


def test_help_says_what_the_skeleton_is_and_what_it_is_not():
    from posematch.ui.new.side import _HELP

    text = {title: " ".join(paragraphs) for title, paragraphs in _HELP}
    assert "no hands and no face" in text["Pose skeleton"] and "guess" in text["Pose skeleton"]
    assert "Analyse" in text["New images"] and "Settings" in text["New images"]
