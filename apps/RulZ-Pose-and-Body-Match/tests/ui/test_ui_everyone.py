"""The screens of "Check everyone in a photo": the switch, the outline and words on a tile, and the
compare view on the person the list matched. A fake engine that finds up to three people, the real
window."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw
from PySide6.QtCore import QRectF, Qt
from PySide6.QtWidgets import QMenu

from posematch.engine.fake import FakeEngine, fake_person, make_fake_image
from posematch.library.rank import RankedEntry
from posematch.ui import settings as settings_module
from posematch.ui import results, theme
from posematch.ui.compare import REPICK_CAPTION, REPICK_CAPTION_EVERYONE
from posematch.ui.results import limbs_line, person_outline, person_words
from posematch.ui.search_options import EVERYONE_HINT, EVERYONE_NAME
from qtutil import pump, settle
from test_ui_flow import analyse, create_library, search  # the helpers
from test_ui_flow import build, windows  # noqa: F401 - the fixtures, used by name
from test_ui_pose_skeleton import act, clipboard_pixels, expected, noted, skeleton_menu

SIZE = (96, 144)
OTHER_PLACES = ((0.8, 0.7), (0.2, 0.35))  # where the second and the third person stand, and how big


class CrowdEngine(FakeEngine):
    """FakeEngine with more people: pixel (1, 0) holds the yaw step of a second person in R and of a
    third in G (0: nobody). Each is smaller than the main one (the third the smallest) and stands to one
    side."""

    def analyse(self, image_rgb, boxes=None):
        people = super().analyse(image_rgb, boxes)
        if boxes is None:
            height, width = image_rgb.shape[:2]
            for step, (at, scale) in zip(image_rgb[0, 1, :2].tolist(), OTHER_PLACES):
                if step:
                    people.append(fake_person(
                        step * 2 - 180, width=width, height=height, scale=scale, center_x=at))
        return people


def crowd_image(path: Path, yaw: int, *others: int, size: tuple[int, int] = SIZE) -> Path:
    """A fake image whose main person is turned by ``yaw`` and the others by ``others``."""
    make_fake_image(path, yaw, size=size)
    with Image.open(path) as opened:
        image = opened.convert("RGB")
    draw = ImageDraw.Draw(image)
    steps = [0, 0]
    for i, (turn, (at, scale)) in enumerate(zip(others, OTHER_PLACES)):
        steps[i] = int(round((turn + 180) / 2))
        person = fake_person(turn, width=size[0], height=size[1], scale=scale, center_x=at)
        draw.rectangle([tuple(person.bbox[:2]), tuple(person.bbox[2:])], outline=(90, 90, 90))
    image.putpixel((1, 0), (steps[0], steps[1], 0))
    image.save(path, format="PNG")
    return path


def make_library(folder: Path) -> Path:
    crowd_image(folder / "crowd.png", 0, 90, -135)  # person 2 is in profile, person 3 from behind
    crowd_image(folder / "pair.png", 46, 0)
    crowd_image(folder / "solo.png", 46)
    return folder


@pytest.fixture
def ready(qapp, tmp_path, build):  # noqa: F811
    window = build(engines=[CrowdEngine()])
    create_library(qapp, window, make_library(tmp_path / "refs"))
    analyse(qapp, window)
    window.ranked_seen = []
    window.host.ranked.connect(lambda _token, result: window.ranked_seen.append(result))
    search(qapp, window, make_fake_image(tmp_path / "query.png", 90))
    settle(qapp, 0.05)
    return window


def rescored(qapp, window, change):
    before = len(window.ranked_seen)
    change()
    pump(qapp, lambda: len(window.ranked_seen) > before, what="the new ranking")
    settle(qapp, 0.05)


def everyone(qapp, window, on: bool = True) -> None:
    rescored(qapp, window, lambda: window.controls.search.everyone_switch.setChecked(on))


def want(qapp, window, facing) -> None:
    combo = window.controls.search.facing_combo
    rescored(qapp, window, lambda: combo.setCurrentIndex(combo.findData(facing)))


def entry(window, name: str) -> RankedEntry:
    return next(e for e in window.results.model.entries() if Path(e.path).name == name)


def opened(qapp, window, name: str):
    window.open_compare(entry(window, name))
    qapp.processEvents()
    return window.compare


def assert_scored_as_listed(window) -> None:
    compare = window.compare
    path = compare.current_entry().path
    listed = next(e for e in window.results.model.entries() if e.path == path)
    assert compare.reference_pick() == listed.person == compare.reference_view.selected()
    assert compare.current_score().total == pytest.approx(listed.total, abs=0.01)


def fake_entry(person: int, box=(10.0, 20.0, 60.0, 120.0), size=(100, 200), limbs: int = 10) -> RankedEntry:
    return RankedEntry("a.png", "a", 50.0, 50.0, None, None, False, limbs, False, None, None, 3, None,
                       person=person, box=box, image_size=size)


# -- the setting and the switch -------------------------------------------------------------------
def test_the_setting_is_off_and_stays_out_of_the_file(tmp_path):
    settings = settings_module.Settings()
    assert settings.check_everyone is False
    settings_module.save(settings, tmp_path)
    path = settings_module.settings_path(tmp_path)
    assert "check_everyone" not in json.loads(path.read_text(encoding="utf-8"))
    settings.check_everyone = True
    settings_module.save(settings, tmp_path)
    assert settings_module.load(tmp_path)[0].check_everyone is True
    bad, warnings = settings_module.from_mapping({"check_everyone": "yes"})
    assert bad.check_everyone is False and "check_everyone" in warnings[0]


def test_the_switch_counts_as_an_option(qapp, tmp_path, ready, build):  # noqa: F811
    window = ready
    options = window.controls.search
    switch = options.everyone_switch
    assert not switch.isChecked() and switch.accessibleName() == EVERYONE_NAME
    assert options.is_default() and not options.has_content()
    options.set_expanded(True)
    assert switch.isVisible()
    texts = [w.text() for w in options.content.findChildren(type(options.summary))]
    assert EVERYONE_HINT in texts and EVERYONE_NAME in texts
    everyone(qapp, window)
    options.set_expanded(False)
    assert options.summary.text() == "Everyone in the photo" and options.reset_button.isVisible()
    window.controls.flush()
    assert settings_module.load(window.data_dir)[0].check_everyone is True

    changed = []
    window.controls.changed.connect(lambda: changed.append(True))
    rescored(qapp, window, options.reset_button.click)
    assert changed == [True] and not switch.isChecked() and options.is_default()
    assert all(e.person == 0 for e in window.results.model.entries())
    window.controls.flush()
    assert settings_module.load(window.data_dir)[0].check_everyone is False

    saved = settings_module.Settings(engine="fake", check_everyone=True)
    again = build(engines=[CrowdEngine()], settings=saved)
    assert again.controls.check_everyone() and again.controls.search.everyone_switch.isChecked()


def test_the_switch_comes_after_the_compared_parts_with_tab(qapp, ready):
    options = ready.controls.search
    options.set_expanded(True)
    seen, widget = [], options.part_switches["head"]
    for _ in range(20):
        widget = widget.nextInFocusChain()
        if widget.focusPolicy() & Qt.FocusPolicy.TabFocus:
            seen.append(widget)
    first_chip = next(iter(options.facing_chips.values()))
    assert seen[0] is options.everyone_switch and seen[1] is first_chip


# -- the list ------------------------------------------------------------------------------------
def test_switching_on_ranks_by_the_best_person(qapp, ready):
    window = ready
    model = window.results.model
    before = {e.path: (e.total, e.person) for e in model.entries()}
    assert all(person == 0 for _total, person in before.values())
    tip = model.index(0, 0).data(Qt.ItemDataRole.ToolTipRole)
    assert tip == model.entries()[0].path

    everyone(qapp, window)
    assert model.rowCount() == 3 and len(window.ranked_seen[-1].people) == 6  # a file once
    crowd = entry(window, "crowd.png")
    assert crowd.person == 1 and crowd.total > before[crowd.path][0]
    assert model.entries()[0].path == crowd.path  # and ranked by that person
    row = [e.path for e in model.entries()].index(crowd.path)
    assert model.index(row, 0).data(Qt.ItemDataRole.ToolTipRole) == f"{crowd.path}\nMatched: person 2 of 3"
    solo = entry(window, "solo.png")
    assert solo.person == 0 and person_words(solo) == ""

    everyone(qapp, window, False)
    assert {e.path: (e.total, e.person) for e in model.entries()} == before


def test_a_file_is_shown_when_any_of_its_people_passes(qapp, ready):
    window = ready
    options = window.controls.search
    options.set_expanded(True)
    everyone(qapp, window)
    assert options.facing_chips["back"].count() == 1  # only person 3 of the crowd
    assert options.facing_chips["front"].count() == 2  # crowd (person 1) and pair (person 2)
    options.facing_chips["back"].setChecked(True)
    assert [(Path(e.path).name, e.person) for e in window.results.model.entries()] == [("crowd.png", 2)]
    options.limbs_spin.setValue(10)
    window.controls.min_score_spin.setValue(100)
    assert window.results.model.rowCount() == 0
    assert window.results.empty.text() == "No match passes the options: only back, at least 10 limbs."
    window.controls.min_score_spin.setValue(0)
    options.facing_chips["back"].setChecked(False)
    assert window.results.model.rowCount() == 3


def test_the_current_tile_stays_when_another_person_wins(qapp, ready):
    window = ready
    grid = window.results.grid
    row = [Path(e.path).name for e in window.results.model.entries()].index("crowd.png")
    grid.setCurrentIndex(window.results.model.index(row, 0))
    everyone(qapp, window)
    assert Path(grid.currentIndex().data(Qt.ItemDataRole.ToolTipRole).split("\n")[0]).name == "crowd.png"


# -- the tile -------------------------------------------------------------------------------------
def test_the_words_of_a_tile():
    assert limbs_line(fake_entry(0)) == "10 limbs"
    assert limbs_line(fake_entry(1, limbs=8)) == "Person 2 of 3 · 8 limbs"


def test_the_outline_is_the_box_scaled_to_the_picture():
    picture = QRectF(20.0, 10.0, 50.0, 100.0)  # half the picture's size
    assert person_outline(fake_entry(1), picture) == QRectF(25.0, 20.0, 25.0, 50.0)
    assert person_outline(fake_entry(0), picture) is None
    assert person_outline(fake_entry(1, box=None), picture) is None
    assert person_outline(fake_entry(1, size=None), picture) is None
    # kept inside the picture, by half the line's width
    wide = fake_entry(1, box=(-50.0, -10.0, 500.0, 900.0))
    assert person_outline(wide, picture) == picture.adjusted(2, 2, -2, -2)
    assert person_outline(fake_entry(1, box=(300.0, 300.0, 400.0, 400.0)), picture) is None
    mirrored = dataclasses.replace(fake_entry(1), mirrored=True, box=(10.0, 20.0, 60.0, 120.0))
    assert person_outline(mirrored, picture) == person_outline(fake_entry(1), picture)


def accent_pixels(window, name: str) -> int:
    grid = window.results.grid
    row = [Path(e.path).name for e in window.results.model.entries()].index(name)
    image = grid.viewport().grab(grid.visualRect(window.results.model.index(row, 0))).toImage()
    accent = theme.colour("accent").rgb()
    return sum(image.pixel(x, y) == accent for x in range(image.width()) for y in range(image.height()))


@pytest.mark.parametrize("new", [False, True])
@pytest.mark.parametrize("mode", [theme.DARK, theme.LIGHT])
def test_only_another_person_is_outlined(qapp, ready, new, mode):
    window = ready
    window.switch_look(new, save=False)
    window.set_theme(mode, save=False)
    window.resize(1280, 800)
    everyone(qapp, window)
    settle(qapp, 0.3)
    assert accent_pixels(window, "crowd.png") > 40
    assert accent_pixels(window, "solo.png") == 0


@pytest.mark.parametrize("new", [False, True])
def test_the_outline_is_round_the_person_and_the_words_are_drawn(qapp, ready, new, monkeypatch):
    drawn = []
    real_outline, real_line = results.person_outline, results.limbs_line
    monkeypatch.setattr(results, "person_outline",
                        lambda e, picture: drawn.append((e.path, picture)) or real_outline(e, picture))
    monkeypatch.setattr(results, "limbs_line", lambda e: drawn.append(real_line(e)) or real_line(e))
    window = ready
    window.switch_look(new, save=False)
    window.resize(1280, 800)
    everyone(qapp, window)
    settle(qapp, 0.3)
    drawn.clear()
    grid, crowd = window.results.grid, entry(window, "crowd.png")
    row = [e.path for e in window.results.model.entries()].index(crowd.path)
    tile = grid.visualRect(window.results.model.index(row, 0))
    image = grid.viewport().grab(tile).toImage()
    assert "Person 2 of 3 · 10 limbs" in drawn
    picture = next(d[1] for d in drawn if isinstance(d, tuple) and d[0] == crowd.path)
    assert picture.width() / picture.height() == pytest.approx(SIZE[0] / SIZE[1], abs=0.02)  # not the frame
    want_area = real_outline(crowd, picture).translated(-tile.left(), -tile.top())
    accent = theme.colour("accent").rgb()
    found = [(x, y) for x in range(image.width()) for y in range(image.height()) if image.pixel(x, y) == accent]
    xs, ys = [x for x, _ in found], [y for _, y in found]
    assert (min(xs), min(ys)) == pytest.approx((want_area.left(), want_area.top()), abs=2)
    assert (max(xs), max(ys)) == pytest.approx((want_area.right(), want_area.bottom()), abs=2)


# -- the compare view -----------------------------------------------------------------------------
def test_compare_opens_on_the_matched_person(qapp, ready):
    window = ready
    everyone(qapp, window)
    compare = opened(qapp, window, "crowd.png")
    assert compare.reference_pick() == 1
    assert_scored_as_listed(window)
    note = compare.reference_note.text()
    assert "person 2 of 3" in note and note.endswith(REPICK_CAPTION_EVERYONE)
    opened(qapp, window, "solo.png")
    assert compare.reference_pick() == 0


def test_compare_follows_the_new_winner(qapp, ready):
    window = ready
    everyone(qapp, window)
    compare = opened(qapp, window, "crowd.png")
    want(qapp, window, "front")
    assert compare.reference_pick() == 0
    assert_scored_as_listed(window)
    want(qapp, window, None)
    assert compare.reference_pick() == 1
    assert_scored_as_listed(window)


def test_switching_updates_an_open_compare_view(qapp, ready):
    window = ready
    compare = opened(qapp, window, "crowd.png")
    assert compare.reference_pick() == 0 and compare.reference_note.text().endswith(REPICK_CAPTION)
    everyone(qapp, window)
    assert compare.reference_pick() == 1 and compare.reference_note.text().endswith(REPICK_CAPTION_EVERYONE)
    assert_scored_as_listed(window)
    everyone(qapp, window, False)
    assert compare.reference_pick() == 0 and compare.reference_note.text().endswith(REPICK_CAPTION)
    assert_scored_as_listed(window)


@pytest.mark.parametrize("clicked", [0, 1, 2])  # 1 is the one shown: a click on it keeps it too
def test_a_clicked_person_stays_until_another_result_is_opened(qapp, ready, clicked):
    window = ready
    everyone(qapp, window)
    compare = opened(qapp, window, "crowd.png")
    compare.reference_view.person_clicked.emit(clicked)
    want(qapp, window, "front")
    assert compare.reference_pick() == clicked
    want(qapp, window, None)
    assert compare.reference_pick() == clicked
    everyone(qapp, window, False)
    assert compare.reference_pick() == clicked
    everyone(qapp, window)
    opened(qapp, window, "crowd.png")
    assert compare.reference_pick() == 1
    want(qapp, window, "front")
    assert compare.reference_pick() == 0  # followed again


def test_compare_follows_the_tile_under_the_view_filters(qapp, ready):
    window = ready
    options = window.controls.search
    options.set_expanded(True)
    everyone(qapp, window)
    compare = opened(qapp, window, "crowd.png")
    options.facing_chips["back"].setChecked(True)  # the tile shows person 3, person 2 has more
    assert compare.reference_pick() == 2
    assert_scored_as_listed(window)
    compare.close()
    opened(qapp, window, "crowd.png")
    assert compare.reference_pick() == 2
    rescored(qapp, window, lambda: window.controls.mirror_switch.setChecked(False))
    pick = compare.reference_pick()
    assert pick == entry(window, "crowd.png").person
    assert_scored_as_listed(window)
    # no tile shows the file: the person the ranking has for it
    window.controls.min_score_spin.setValue(100)
    settle(qapp, 0.05)
    assert window.results.model.rowCount() == 0 and compare.reference_pick() == 1


def test_the_menus_know_the_mirrored_state_of_the_new_ranking(qapp, ready):
    window = ready
    everyone(qapp, window)
    compare = opened(qapp, window, "crowd.png")
    seen = set()
    for facing in ("front", "profile_left", None):
        want(qapp, window, facing)
        listed = entry(window, "crowd.png")
        assert compare.current_entry().mirrored == listed.mirrored == compare.current_score().mirrored
        seen.add((listed.person, listed.mirrored))
    assert (1, True) in seen and (1, False) in seen


def test_the_note_of_an_unreadable_picture_stays_after_a_slider(qapp, ready):
    window = ready
    crowd = entry(window, "crowd.png")
    Path(crowd.path).unlink()
    compare = opened(qapp, window, "crowd.png")
    unreadable = "The reference image could not be read."
    pump(qapp, lambda: compare.reference_note.text() == unreadable, what="the note")
    everyone(qapp, window)  # follows to another person, and scores again
    assert compare.reference_pick() == 1 and compare.reference_note.text() == unreadable
    opened(qapp, window, "pair.png")
    assert "2 people found" in compare.reference_note.text()


def test_a_file_that_left_the_ranking_goes_back_to_the_first_person(qapp, ready):
    window = ready
    everyone(qapp, window)
    compare = opened(qapp, window, "crowd.png")
    compare.follow_ranking(None)
    assert compare.reference_pick() == 0 and compare.current_score().status == "ok"


def test_a_person_that_is_not_saved_any_more_is_the_first(qapp, ready):
    window = ready
    everyone(qapp, window)
    crowd = entry(window, "crowd.png")
    window.open_compare(dataclasses.replace(crowd, person=7))
    compare = window.compare
    assert compare.reference_pick() == 0 and compare.current_score().status == "ok"
    opened(qapp, window, "crowd.png")
    compare.follow_ranking(dataclasses.replace(crowd, person=7))
    assert compare.reference_pick() == 0 and compare.current_score().status == "ok"


# -- the pose skeleton ----------------------------------------------------------------------------
def test_the_pose_skeleton_is_of_the_matched_person(qapp, ready):
    window = ready
    everyone(qapp, window)
    crowd = entry(window, "crowd.png")
    menu = QMenu(window)
    window.results.context_menu_requested.emit(crowd, menu)
    act(skeleton_menu(menu), "Copy pose skeleton")
    noted(qapp, window.note, "Copied the pose skeleton")
    assert np.array_equal(clipboard_pixels(), expected(window, crowd, person=1))

    compare = opened(qapp, window, "crowd.png")
    compare.reference_view.person_clicked.emit(2)
    menu = QMenu(compare)
    compare.context_menu_requested.emit(compare.current_entry(), False, menu)
    qapp.clipboard().clear()
    act(skeleton_menu(menu), "Copy pose skeleton")
    pump(qapp, lambda: not qapp.clipboard().image().isNull(), what="the skeleton")
    assert np.array_equal(clipboard_pixels(), expected(window, crowd, person=2))
