"""The compare view, offscreen: the fake engine analyses a small multi-person library in a temp
folder, the library is ranked, and each result is opened in the view. Nothing here reads the real
data folder."""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, replace
from pathlib import Path

import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QDrag, QMouseEvent
from PySide6.QtWidgets import QApplication, QMenu
from PySide6.QtCore import QMimeData
from scoring_equivalence import Diffs, compare_scores

from posematch.contract import ScoreWeights
from posematch.engine.fake import FakeEngine, fake_person, make_fake_image
from posematch.engine.runner import InProcessRunner
from posematch.library import add_sources, analyse_input, index_library, rank_library
from posematch.library.rank import RankedEntry
from posematch.scoring import facing_of, score_pair
from posematch.ui import compare, theme
from posematch.ui.compare import CompareContext, CompareWindow, limb_verdict
from qtutil import pump, settle

ENGINE_ID = FakeEngine().engine_id
REFS = (  # name, yaw, make_fake_image options
    ("a_front.png", 0, {"second_person": True}),
    ("b_p30_arm.png", 30, {"raised_arm": True, "second_person": True}),
    ("c_m60.png", -60, {}),
    ("d_m30_rarm.png", -30, {"raised_right_arm": True}),  # the mirror image of the query
    ("e_p90.png", 90, {"second_person": True}),
    ("f_legs.png", 20, {"hide_legs": True}),
)


@dataclass
class Env:
    data: Path
    query_path: Path
    people: list
    size: tuple[int, int]
    entries: list[RankedEntry]
    weights: ScoreWeights

    def ctx(self, entry: RankedEntry, **changes) -> CompareContext:
        base = CompareContext(
            entry=entry, input_path=str(self.query_path), input_people=self.people, query_index=0,
            input_size=self.size, data_dir=self.data, engine_id=ENGINE_ID, has_joint_conf=True,
            weights=self.weights, allow_mirror=True,
        )
        return replace(base, **changes)

    def entry(self, name: str) -> RankedEntry:
        return next(e for e in self.entries if Path(e.path).name == name)


@pytest.fixture
def env(tmp_path) -> Env:
    data, folder = tmp_path / "data", tmp_path / "refs"
    for name, yaw, options in REFS:
        make_fake_image(folder / name, yaw, **options)
    add_sources(data, "L", [folder])
    index_library(data, "L", FakeEngine(), "cpu")
    query = make_fake_image(tmp_path / "query.png", 30, raised_arm=True, second_person=True)
    runner = InProcessRunner(FakeEngine(), "cpu")
    try:
        found = analyse_input(runner, query)
    finally:
        runner.close()
    weights = ScoreWeights(0.6, 0.4, "average")
    result = rank_library(data, "L", ENGINE_ID, True, found.people[0], weights=weights, allow_mirror=True)
    assert len(result.ranked) == len(REFS)
    return Env(data, query, found.people, (found.width, found.height), result.ranked, weights)


@pytest.fixture
def make_window(qapp):
    made: list[CompareWindow] = []

    def make() -> CompareWindow:
        window = CompareWindow()
        made.append(window)
        window.show()
        qapp.processEvents()
        return window

    yield make
    from PySide6.QtCore import QCoreApplication

    for window in made:
        window.close()
        window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    qapp.processEvents()


def load_images(qapp, window: CompareWindow) -> None:
    pump(qapp, lambda: window.reference_view.hasImage() and window.input_view.hasImage(), what="the images")


def second_person(yaw=-60, **options):
    return fake_person(yaw, width=96, height=144, scale=0.5, center_x=0.8, **options)


def with_distinct_second_person(monkeypatch, **person) -> None:
    """Every reference gets a second person with another pose (the fake engine's second person has
    the same pose as the first, so re-picking it would not change the score)."""
    real = compare.load_people
    person = person or {"yaw": -60, "raised_arm": True}

    def load(conn, file_id, engine_id):
        people = real(conn, file_id, engine_id)
        return people[:1] + [second_person(**person)]

    monkeypatch.setattr(compare, "load_people", load)


def point_of(view, x: float, y: float) -> QPointF:
    """The widget position of a pixel of the original image."""
    rect = view.fit_rect()
    scale = rect.width() / view.source_size()[0]
    return QPointF(rect.left() + x * scale, rect.top() + y * scale)


def centre(person) -> tuple[float, float]:
    x0, y0, x1, y1 = person.bbox
    return (x0 + x1) / 2, (y0 + y1) / 2


def mouse(view, kind, pos: QPointF, button=Qt.MouseButton.LeftButton, buttons=Qt.MouseButton.LeftButton):
    event = QMouseEvent(kind, pos, view.mapToGlobal(pos), button, buttons, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(view, event)


# -- 1: the same person the list scored ---------------------------------------------------------


def click(view, pos: QPointF) -> None:
    mouse(view, QEvent.Type.MouseButtonPress, pos)
    mouse(view, QEvent.Type.MouseButtonRelease, pos, buttons=Qt.MouseButton.NoButton)


def test_every_entry_shows_the_score_the_grid_has(qapp, env, make_window):
    window = make_window()
    assert any(e.mirrored for e in env.entries) and any(not e.mirrored for e in env.entries)
    diffs = Diffs()
    for entry in env.entries:
        window.show_entry(env.ctx(entry))
        score = window.current_score()
        assert score is not None and score.status == "ok"
        where = Path(entry.path).name
        compare_scores(entry, score, env.weights.combine, diffs, where)
        diffs.equal("mirrored", score.mirrored, entry.mirrored, where)
        diffs.equal("limbs_compared", score.limbs_compared, entry.limbs_compared, where)
        diffs.equal("facing_uncertain", score.facing_uncertain, entry.facing_uncertain, where)
        assert window.current_entry() is entry
        assert window.total_label.text() == str(round(entry.total))  # and the number on screen
        assert window.windowTitle() == where
        assert window.mirrored_badge.isVisible() == entry.mirrored
    diffs.check()


def test_scores_show_before_the_images_arrive(qapp, env, make_window):
    window = make_window()
    window.show_entry(env.ctx(env.entries[0]))
    assert window.current_score() is not None and window.total_label.text()  # no event loop turn yet
    assert not window.reference_view.hasImage()
    load_images(qapp, window)
    assert window.reference_view.source_size() == (96, 144)
    assert len(window.reference_view.shown_people()) in (1, 2)


def test_view_shows_every_part_of_the_breakdown(qapp, env, make_window):
    window = make_window()
    entry = env.entry("b_p30_arm.png")
    window.show_entry(env.ctx(entry))
    score = window.current_score()
    assert list(window.limb_rows) == list(compare.LIMB_NAMES)
    words = {limb.name: window.limb_rows[limb.name][2].text() for limb in score.limbs}
    for limb in score.limbs:
        angle, value, badge = window.limb_rows[limb.name]
        if limb.compared:
            assert angle.text() == f"{limb.angle_deg:.0f}{compare.DEGREE}"
            assert value.text() == str(round(limb.score))
            assert words[limb.name] in ("agrees", "partly", "differs")
        else:
            assert words[limb.name] == "not compared" and badge.tone() == "neutral"
    assert "Left upper arm" in [w.text() for w in window.findChildren(compare.Label)]
    face = facing_of(env.people[0])
    assert window.input_facing.text() == f"Input: {compare.facing_text(face)}"
    assert re.search(r"\d+" + compare.DEGREE, window.input_facing.text())
    assert window.reference_facing.text().startswith("Reference: ")
    assert f"{round(score.facing_angle_deg)}{compare.DEGREE}" in window.facing_diff.text()
    assert str(round(score.pose)) in window.parts_label.text() and str(round(score.facing)) in window.parts_label.text()


def test_limb_words_and_tones_by_threshold():
    assert limb_verdict(None) == ("not compared", "neutral")
    assert limb_verdict(100.0) == ("agrees", "ok")
    assert limb_verdict(compare.LIMB_AGREES_MIN) == ("agrees", "ok")
    assert limb_verdict(compare.LIMB_AGREES_MIN - 0.01) == ("partly", "warn")
    assert limb_verdict(compare.LIMB_PARTLY_MIN) == ("partly", "warn")
    assert limb_verdict(compare.LIMB_PARTLY_MIN - 0.01) == ("differs", "danger")
    assert limb_verdict(0.0) == ("differs", "danger")
    assert (compare.LIMB_AGREES_MIN, compare.LIMB_PARTLY_MIN) == (75.0, 50.0)


def test_facing_text_has_words_degrees_and_uncertain():
    from posematch.contract import Facing

    assert compare.facing_text(Facing(-40.0, 0.0, "three-quarter, toward image left", False)) == (
        "Three-quarter, toward image left, 40" + compare.DEGREE
    )
    assert compare.facing_text(Facing(5.0, 0.0, "facing camera", True)).endswith("(uncertain)")
    assert "Cannot tell" in compare.facing_text(None)


# -- 2: re-picking a person in the reference ---------------------------------------------------


def test_repick_scores_the_other_person(qapp, env, make_window, monkeypatch):
    with_distinct_second_person(monkeypatch)
    window = make_window()
    entry = env.entry("c_m60.png")
    window.show_entry(env.ctx(entry))
    load_images(qapp, window)
    first = window.current_score()
    second_person = window.reference_view.shown_people()[1]
    want = score_pair(env.people[0], second_person, env.weights, True, has_joint_conf=True)
    assert abs(want.total - first.total) > 1.0  # the two people really differ

    view = window.reference_view
    mouse(view, QEvent.Type.MouseButtonPress, point_of(view, *centre(second_person)))
    mouse(view, QEvent.Type.MouseButtonRelease, point_of(view, *centre(second_person)), buttons=Qt.MouseButton.NoButton)
    assert window.reference_pick() == 1 and view.selected() == 1
    got = window.current_score()
    assert got.total == pytest.approx(want.total, abs=1e-9) and got.pose == pytest.approx(want.pose, abs=1e-9)
    assert window.total_label.text() == str(round(want.total))
    assert compare.REPICK_CAPTION in window.reference_note.text()
    assert window.current_entry() is entry  # the grid's entry is not changed
    assert entry.total == env.entry("c_m60.png").total

    window.show_entry(env.ctx(entry))  # a new entry starts at the first person again
    assert window.reference_pick() == 0 and window.current_score().total == pytest.approx(first.total, abs=1e-9)


def test_a_person_that_cannot_be_compared_shows_words_and_no_numbers(qapp, env, make_window, monkeypatch):
    real = compare.load_people

    def load(conn, file_id, engine_id):
        people = real(conn, file_id, engine_id)
        nobody = fake_person(0, hide_legs=True, width=96, height=144, scale=0.5, center_x=0.8)
        conf = nobody.conf.copy()
        conf[:] = 0.0  # no joint visible at all
        return people[:1] + [replace(nobody, conf=conf)]

    monkeypatch.setattr(compare, "load_people", load)
    window = make_window()
    window.show_entry(env.ctx(env.entry("a_front.png")))
    load_images(qapp, window)
    view = window.reference_view
    target = QPointF(point_of(view, 96 * 0.8, 72))
    click(view, target)
    assert window.reference_pick() == 1
    score = window.current_score()
    assert score.status == "not_enough_body" and score.total is None
    assert "Not enough of the body" in window.parts_label.text()
    assert not re.search(r"\d", window.total_label.text() + window.parts_label.text())
    assert not window.facing_block.isVisible() and not window.limb_block.isVisible()
    assert not window.mirrored_badge.isVisible() and not window.flip_switch.isEnabled()
    click(view, point_of(view, 96 * 0.5, 72))  # back to the first person
    assert window.reference_pick() == 0 and window.current_score().status == "ok"
    assert window.limb_block.isVisible()


# -- 3: the flipped view -----------------------------------------------------------------------


def test_flipped_view_default_and_click_maps_back(qapp, env, make_window, monkeypatch):
    with_distinct_second_person(monkeypatch, yaw=-30, raised_right_arm=True)  # still a mirrored pair
    window = make_window()
    mirrored = env.entry("d_m30_rarm.png")
    assert mirrored.mirrored
    window.show_entry(env.ctx(mirrored))
    load_images(qapp, window)
    view = window.reference_view
    assert window.flip_switch.isEnabled() and window.flip_switch.isChecked()
    assert window.is_flipped() and view.is_flipped()
    width = view.source_size()[0]
    assert view.shown_image().width() == 96

    # The second person sits at the right of the file; flipped, it is at the left.
    people = _saved_people(env, mirrored, yaw=-30, raised_right_arm=True)
    cx, cy = centre(people[1])
    assert cx > width / 2
    mirrored_pos = point_of(view, (width - 1) - cx, cy)
    click(view, mirrored_pos)
    assert window.reference_pick() == 1
    assert window.reference_facing.text().startswith("Reference (flipped): ")

    window.flip_switch.click()  # off: the click position is the unmirrored one again
    assert not window.is_flipped() and not view.is_flipped()
    assert window.reference_facing.text().startswith("Reference: ")
    click(view, point_of(view, *centre(people[0])))
    assert window.reference_pick() == 0
    click(view, point_of(view, cx, cy))
    assert window.reference_pick() == 1


def _saved_people(env, entry, **person):
    from posematch.library import connect_readonly, load_people

    conn = connect_readonly(env.data)
    try:
        people = load_people(conn, entry.file_id, ENGINE_ID)
    finally:
        conn.close()
    return people[:1] + [second_person(**(person or {"yaw": -60, "raised_arm": True}))]


def test_flip_switch_is_off_and_disabled_for_a_pair_that_is_not_mirrored(qapp, env, make_window):
    window = make_window()
    plain = env.entry("b_p30_arm.png")
    assert not plain.mirrored
    window.show_entry(env.ctx(plain))
    assert not window.flip_switch.isChecked() and not window.flip_switch.isEnabled()
    assert not window.is_flipped() and not window.mirrored_badge.isVisible()
    window.flip_switch.setChecked(True)  # even forced on, a pair that is not mirrored is not shown flipped
    assert not window.is_flipped()


def test_flipped_image_and_skeleton_are_mirrored_left_to_right(qapp, env, make_window):
    window = make_window()
    window.show_entry(env.ctx(env.entry("d_m30_rarm.png")))
    load_images(qapp, window)
    view = window.reference_view
    flipped_image, flipped_people = view.shown_image(), view.shown_people()
    window.flip_switch.click()
    plain_image, plain_people = view.shown_image(), view.shown_people()
    assert flipped_image.flipped(Qt.Orientation.Horizontal) == plain_image
    x_plain, x_flip = plain_people[0].joints2d[:, 0], flipped_people[0].joints2d[:, 0]
    from posematch.contract import SWAP_INDEX

    assert (x_flip == pytest.approx((95.0 - x_plain)[SWAP_INDEX], abs=1e-4))


# -- 4: scoring settings and clear -------------------------------------------------------------


def test_update_scoring_follows_weights_mirror_and_person(qapp, env, make_window):
    window = make_window()
    entry = env.entry("d_m30_rarm.png")
    window.show_entry(env.ctx(entry))
    load_images(qapp, window)
    ref = _saved_people(env, entry)[0]
    assert window.is_flipped()

    pose_only = ScoreWeights(1.0, 0.0, "average")
    window.update_scoring(env.people, 0, pose_only, True)
    want = score_pair(env.people[0], ref, pose_only, True, has_joint_conf=True)
    assert window.current_score().total == pytest.approx(want.total, abs=1e-9)
    assert window.total_label.text() == str(round(want.total))
    assert window.is_flipped()  # still mirrored: the user's switch is kept

    window.flip_switch.click()  # the user turns the flipped view off
    window.update_scoring(env.people, 0, pose_only, True)
    assert not window.is_flipped()  # the mirrored state did not change: the choice stays

    window.update_scoring(env.people, 0, env.weights, False)  # mirror matching off
    want = score_pair(env.people[0], ref, env.weights, False, has_joint_conf=True)
    assert not window.current_score().mirrored and window.current_score().total == pytest.approx(want.total, abs=1e-9)
    assert not window.flip_switch.isEnabled() and not window.is_flipped()

    window.update_scoring(env.people, 0, env.weights, True)  # mirrored again: the default is back on
    assert window.current_score().mirrored and window.is_flipped()

    window.update_scoring(env.people[1:], 0, env.weights, True)  # another input person
    want = score_pair(env.people[1], ref, env.weights, True, has_joint_conf=True)
    assert window.current_score().total == pytest.approx(want.total, abs=1e-9)
    assert window.input_view.selected() == 0 and len(window.input_view._people) == 1


def test_update_scoring_weights_change_the_total(qapp, env, make_window):
    window = make_window()
    entry = env.entry("e_p90.png")  # pose and facing differ here, so the weights matter
    window.show_entry(env.ctx(entry))
    ref = _saved_people(env, entry)[0]
    for weights in (ScoreWeights(1.0, 0.0, "average"), ScoreWeights(0.0, 1.0, "average"), ScoreWeights(0.3, 0.7, "product")):
        window.update_scoring(env.people, 0, weights, True)
        want = score_pair(env.people[0], ref, weights, True, has_joint_conf=True)
        assert window.current_score().total == pytest.approx(want.total, abs=1e-9)
        assert window.total_label.text() == str(round(want.total))
    assert abs(score_pair(env.people[0], ref, ScoreWeights(1, 0), True).total
               - score_pair(env.people[0], ref, ScoreWeights(0, 1), True).total) > 1.0

def test_clear_leaves_nothing_of_the_old_entry(qapp, env, make_window):
    window = make_window()
    window.show_entry(env.ctx(env.entries[0]))
    load_images(qapp, window)
    assert window.current_score() is not None
    window.clear("The input changed.")
    assert window.current_entry() is None and window.current_score() is None
    assert not window.score_block.isVisible() and not window.limb_block.isVisible()
    assert window.message.text() == "The input changed." and window.message.isVisible()
    assert not window.input_view.hasImage() and not window.reference_view.hasImage()
    assert window.input_view._people == [] and window.reference_view.shown_people() == []
    assert window.reference_name.text() == "" and window.reference_note.text() == ""
    assert not window.is_flipped() and window.windowTitle() == "Compare"
    window.update_scoring(env.people, 0, env.weights, True)  # nothing to update: no error, nothing shown
    assert window.current_score() is None


def test_show_entry_clears_the_note_of_the_entry_before(qapp, env, make_window):
    window = make_window()
    window.show_entry(env.ctx(env.entries[0]))
    window.show_note("muted", "The flipped copy is ready to drag.")
    assert window.status_note.text() != ""
    window.show_entry(env.ctx(env.entries[1]))
    assert window.status_note.text() == ""


# -- 5: a stale decode -------------------------------------------------------------------------


def test_an_older_decode_never_lands_on_a_newer_entry(qapp, env, make_window, monkeypatch, tmp_path):
    from posematch.ui import input_panel

    a_entry, b_entry = env.entry("a_front.png"), env.entry("c_m60.png")
    big = make_fake_image(tmp_path / "other" / "big.png", 0, size=(120, 160))  # B's file has another size
    b_entry = replace(b_entry, path=str(big))
    gates = {a_entry.path: threading.Event(), b_entry.path: threading.Event()}
    started = threading.Event()
    real = input_panel.decode_preview

    def slow(path):
        if path in gates:
            if path == a_entry.path:
                started.set()
            assert gates[path].wait(20)
        return real(path)

    monkeypatch.setattr(input_panel, "decode_preview", slow)
    window = make_window()
    window.show_entry(env.ctx(a_entry))
    pump(qapp, started.is_set, what="A's decode to start")
    window.show_entry(env.ctx(b_entry))
    gates[a_entry.path].set()
    settle(qapp, 0.4)
    assert not window.reference_view.hasImage()  # A's image was dropped, B's is still waiting
    gates[b_entry.path].set()
    pump(qapp, window.reference_view.hasImage, what="B's image")
    settle(qapp, 0.2)
    assert window.reference_view.source_size() == (120, 160)
    assert window.current_entry().path == b_entry.path


def test_clear_drops_a_decode_that_is_still_running(qapp, env, make_window, monkeypatch):
    from posematch.ui import input_panel

    gate, started = threading.Event(), threading.Event()
    real = input_panel.decode_preview

    def slow(path):
        started.set()
        assert gate.wait(20)
        return real(path)

    monkeypatch.setattr(input_panel, "decode_preview", slow)
    window = make_window()
    window.show_entry(env.ctx(env.entries[0]))
    pump(qapp, started.is_set, what="a decode to start")
    window.clear()
    gate.set()
    settle(qapp, 0.5)
    assert not window.reference_view.hasImage() and not window.input_view.hasImage()


# -- 6: the context-menu hook ------------------------------------------------------------------


def test_context_menu_hook(qapp, env, make_window, monkeypatch):
    shown = []
    monkeypatch.setattr(QMenu, "popup", lambda self, *a, **k: shown.append(self))
    window = make_window()
    window.show_entry(env.ctx(env.entry("d_m30_rarm.png")))
    view = window.reference_view

    view.customContextMenuRequested.emit(QPoint(5, 5))  # no slot: nothing is shown
    assert shown == []

    got = []

    def slot(entry, flipped, menu):
        got.append((entry, flipped))
        menu.addAction("Do something")

    window.context_menu_requested.connect(slot)
    view.customContextMenuRequested.emit(QPoint(5, 5))
    assert len(shown) == 1 and [a.text() for a in shown[0].actions()] == ["Do something"]
    assert got == [(window.current_entry(), True)]  # a mirrored pair shows flipped by default
    window.flip_switch.click()
    view.customContextMenuRequested.emit(QPoint(5, 5))
    assert got[-1] == (window.current_entry(), False)

    window.clear()
    n = len(shown)
    view.customContextMenuRequested.emit(QPoint(5, 5))
    assert len(shown) == n  # nothing open: no menu


# -- 7: the drag hook --------------------------------------------------------------------------


def _drag_setup(qapp, env, make_window, monkeypatch):
    drags = []
    monkeypatch.setattr(
        QDrag, "exec", lambda self, *a, **k: drags.append((self.mimeData(), a)) or Qt.DropAction.CopyAction
    )
    window = make_window()
    window.show_entry(env.ctx(env.entry("d_m30_rarm.png")))
    load_images(qapp, window)
    view = window.reference_view
    start = point_of(view, 48, 72)
    far = QPointF(start.x() + QApplication.startDragDistance() + 6, start.y())
    return window, view, start, far, drags


def test_drag_out_of_the_reference_pane(qapp, env, make_window, monkeypatch):
    window, view, start, far, drags = _drag_setup(qapp, env, make_window, monkeypatch)
    calls = []

    def provider(entry, flipped):
        calls.append((entry, flipped))
        mime = QMimeData()
        mime.setText("handed over")
        return mime

    window.drag_mime_provider = provider
    mouse(view, QEvent.Type.MouseButtonPress, start)
    mouse(view, QEvent.Type.MouseMove, far, button=Qt.MouseButton.NoButton)
    assert calls == [(window.current_entry(), True)]
    assert len(drags) == 1 and drags[0][0].text() == "handed over" and drags[0][1] == (Qt.DropAction.CopyAction,)
    mouse(view, QEvent.Type.MouseMove, QPointF(far.x() + 20, far.y()), button=Qt.MouseButton.NoButton)
    assert len(drags) == 1  # one press, one drag
    mouse(view, QEvent.Type.MouseButtonRelease, far, buttons=Qt.MouseButton.NoButton)

    window.flip_switch.click()  # flipped off: the provider is told
    mouse(view, QEvent.Type.MouseButtonPress, start)
    mouse(view, QEvent.Type.MouseMove, far, button=Qt.MouseButton.NoButton)
    assert calls[-1][1] is False and len(drags) == 2


def test_press_without_movement_picks_and_starts_no_drag(qapp, env, make_window, monkeypatch):
    window, view, start, far, drags = _drag_setup(qapp, env, make_window, monkeypatch)
    window.drag_mime_provider = lambda entry, flipped: QMimeData()
    mouse(view, QEvent.Type.MouseButtonPress, start)
    near = QPointF(start.x() + 1, start.y())
    mouse(view, QEvent.Type.MouseMove, near, button=Qt.MouseButton.NoButton)
    mouse(view, QEvent.Type.MouseButtonRelease, near, buttons=Qt.MouseButton.NoButton)
    assert drags == [] and window.reference_pick() == 0
    # A move with no button held (no press) never drags either.
    mouse(view, QEvent.Type.MouseMove, far, button=Qt.MouseButton.NoButton, buttons=Qt.MouseButton.NoButton)
    assert drags == []


def test_no_provider_or_no_mime_means_no_drag(qapp, env, make_window, monkeypatch):
    window, view, start, far, drags = _drag_setup(qapp, env, make_window, monkeypatch)
    assert window.drag_mime_provider is None
    mouse(view, QEvent.Type.MouseButtonPress, start)
    mouse(view, QEvent.Type.MouseMove, far, button=Qt.MouseButton.NoButton)
    assert drags == []
    window.drag_mime_provider = lambda entry, flipped: None  # the provider declines
    mouse(view, QEvent.Type.MouseButtonPress, start)
    mouse(view, QEvent.Type.MouseMove, far, button=Qt.MouseButton.NoButton)
    assert drags == []


# -- 8: a reference that cannot be read --------------------------------------------------------


def test_missing_database_or_row_or_people_gives_a_message(qapp, env, make_window, tmp_path):
    window = make_window()
    entry = env.entries[0]
    window.show_entry(env.ctx(entry, data_dir=tmp_path / "no-such-folder"))  # no database
    assert window.current_score() is None and window.message.isVisible()
    assert "could not be read" in window.message.text()
    assert not window.score_block.isVisible()

    window.show_entry(env.ctx(replace(entry, file_id=999_999)))  # a file the database does not know
    assert window.current_score() is None and "No saved person" in window.message.text()

    window.show_entry(env.ctx(entry, engine_id="another-engine"))  # nothing saved for this engine
    assert window.current_score() is None and window.message.isVisible()

    window.show_entry(env.ctx(entry))  # and it recovers
    assert window.current_score() is not None and not window.message.isVisible()


def test_a_missing_input_person_and_a_missing_image_file(qapp, env, make_window, tmp_path):
    window = make_window()
    window.show_entry(env.ctx(env.entries[0], input_people=[], query_index=0))
    assert window.current_score() is None and "No person" in window.message.text()
    gone = replace(env.entries[0], path=str(tmp_path / "gone.png"))
    window.show_entry(env.ctx(gone))
    assert window.current_score() is not None  # the saved poses are enough to score
    pump(qapp, lambda: "could not be read" in window.reference_note.text(), what="the note")
    assert not window.reference_view.hasImage()


# -- 9: painting -------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["dark", "light"])
def test_both_themes_paint_the_filled_view(qapp, env, make_window, mode):
    theme.apply(qapp, mode)
    window = make_window()
    window.show_entry(env.ctx(env.entry("d_m30_rarm.png")))
    load_images(qapp, window)
    image = window.grab().toImage()
    assert image.width() >= compare.WINDOW_MIN_SIZE[0] and image.height() >= compare.WINDOW_MIN_SIZE[1]
    window.flip_switch.click()
    assert not window.grab().isNull()
    window.clear("Cleared.")
    assert not window.grab().isNull()
    theme.retheme(window)


def test_no_colour_literal_in_compare_py():
    text = Path(compare.__file__).read_text(encoding="utf-8")
    assert not re.search(r"#[0-9a-fA-F]{3,8}\b", text)
    assert not re.search(r"\brgba?\(\s*[\d.]", text)


def test_window_is_non_modal_with_the_minimum_size(qapp, make_window):
    window = make_window()
    assert not window.isModal()
    assert (window.minimumWidth(), window.minimumHeight()) == compare.WINDOW_MIN_SIZE
    assert window.drag_mime_provider is None
