"""Search options (the controls panel): a wanted facing, parts left out of the comparison and
"Show only", in both looks. The fake engine, the real window."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PySide6.QtCore import Qt

from posematch.engine.fake import make_fake_image
from posematch.library.rank import GroupEntry, RankedEntry, RankResult
from posematch.library.view import ViewFilters, facing_counts
from posematch.query_options import QueryOptions
from posematch.ui import compare as compare_module
from posematch.ui import settings as settings_module
from posematch.ui import theme
from posematch.ui.results import PARTS_TOO_LITTLE, ResultsPanel, tile_size
from posematch.ui.search_options import EVERY_PART_COUNTS, NOT_BOTH
from qtutil import pump, settle
from test_ui_flow import analyse, create_library, search  # the helpers
from test_ui_flow import build, windows  # noqa: F401 - the fixtures, used by name

NEW_KEYS = {"facing_wanted", "ignore_parts", "show_facings", "legs_in_frame", "arms_in_frame", "min_limbs"}
REFS = (
    ("front.png", 0, {}), ("p30.png", 30, {}), ("p30_arm.png", 30, {"raised_arm": True}),
    ("p90.png", 90, {}), ("m60.png", -60, {}), ("waist.png", 30, {"hide_legs": True}),
)


@pytest.fixture
def ready(qapp, tmp_path, build):  # noqa: F811
    window = build()
    folder = tmp_path / "refs"
    for name, yaw, options in REFS:
        make_fake_image(folder / name, yaw, **options)
    create_library(qapp, window, folder)
    analyse(qapp, window)
    window.ranked_seen = []
    window.host.ranked.connect(lambda _token, result: window.ranked_seen.append(result))
    return window


def query(tmp_path, name="query.png", yaw=30, **options):
    return make_fake_image(tmp_path / name, yaw, **options)


def rescored(qapp, window, change):
    """Make a change and wait until the ranking it asks for is shown."""
    before = len(window.ranked_seen)
    change()
    pump(qapp, lambda: len(window.ranked_seen) > before, what="the new ranking")
    settle(qapp, 0.05)


def names(window) -> list[str]:
    return [Path(e.path).name for e in window.results.model.entries()]


def want(window, facing):
    combo = window.controls.search.facing_combo
    combo.setCurrentIndex(combo.findData(facing))


def switch(window, part):
    return window.controls.search.part_switches[part]


def watch_scores(window, monkeypatch) -> list:
    asked = []
    real = window.host.score
    monkeypatch.setattr(window.host, "score", lambda *a: (asked.append(a[2]), real(*a))[1])
    return asked


def compare_matches_list(qapp, window):
    for entry in window.results.model.entries():
        window.open_compare(entry)
        qapp.processEvents()
        assert abs(window.compare.current_score().total - entry.total) < 0.01, entry.path


def test_defaults_change_nothing(qapp, tmp_path, ready, monkeypatch):
    window = ready
    asked = watch_scores(window, monkeypatch)
    search(qapp, window, query(tmp_path))
    assert asked[-1] is window._analysis.people[0]
    assert window.controls.query_options() == QueryOptions()
    assert window.controls.view_filters() == ViewFilters()
    assert len(names(window)) == len(REFS)
    panel = window.controls.search
    assert not panel.expanded() and panel.body.isHidden()
    assert panel.summary.isHidden() and panel.reset_button.isHidden()
    window.controls.flush()
    saved = json.loads((window.data_dir / "settings.json").read_text(encoding="utf-8"))
    assert not NEW_KEYS & saved.keys()


def test_a_wanted_facing_reranks_and_the_compare_view_agrees(qapp, tmp_path, ready):
    window = ready
    search(qapp, window, query(tmp_path))
    assert names(window)[0] != "p90.png"
    drawn = window.input_panel.image_view
    rescored(qapp, window, lambda: want(window, "profile_right"))
    assert names(window)[0] == "p90.png"
    compare_matches_list(qapp, window)
    view = window.compare
    assert view.wanted_facing.text() == "Wanted: profile, toward image right"
    assert not view.wanted_facing.isHidden()
    assert view.input_facing.text().startswith("Input: Three-quarter")  # the input's own
    assert "from the wanted facing by" in view.facing_diff.text()
    assert view.input_view._people[0] is window._analysis.people[0]  # drawn as it is
    assert drawn.selected() == 0
    rescored(qapp, window, lambda: want(window, None))  # the open compare view follows
    assert view.wanted_facing.isHidden() and "from the wanted" not in view.facing_diff.text()
    entry = next(e for e in window.results.model.entries() if e.path == view.current_entry().path)
    assert abs(view.current_score().total - entry.total) < 0.01


def test_leaving_the_legs_out(qapp, tmp_path, ready):
    window = ready
    search(qapp, window, query(tmp_path))
    before = {e.path: e.limbs_compared for e in window.results.model.entries()}
    window.open_compare(window.results.model.entries()[0])
    rescored(qapp, window, lambda: switch(window, "legs").click())
    after = {e.path: e.limbs_compared for e in window.results.model.entries()}
    assert any(after[path] == before[path] - 4 for path in before)
    view = window.compare
    assert view.limb_rows["left_shin"][2].text() == compare_module.LEFT_OUT
    assert view.limb_rows["head"][2].text() != compare_module.LEFT_OUT
    compare_matches_list(qapp, window)


def test_a_slider_scores_the_same_person_object_again(qapp, tmp_path, ready, monkeypatch):
    window = ready
    asked = watch_scores(window, monkeypatch)
    search(qapp, window, query(tmp_path))
    rescored(qapp, window, lambda: want(window, "back"))
    rescored(qapp, window, lambda: window.controls.pose_slider.setValue(70))
    rescored(qapp, window, lambda: window.controls.facing_slider.setValue(30))
    assert asked[-1] is asked[-2] is asked[-3]
    assert asked[-1] is not window._analysis.people[0]


def test_a_new_input_checks_the_switches_again(qapp, tmp_path, ready, monkeypatch):
    window = ready
    search(qapp, window, query(tmp_path))
    assert all(switch(window, p).isEnabled() for p in ("arms", "legs", "head"))
    caption = window.controls.search.parts_caption
    assert caption.isHidden()
    rescored(qapp, window, lambda: search(qapp, window, query(tmp_path, "waist.png", hide_legs=True)))
    assert not switch(window, "arms").isEnabled() and switch(window, "arms").isChecked()
    assert switch(window, "legs").isEnabled()
    assert caption.text() == "This input shows too little of the body to leave out the arms."
    rescored(qapp, window, lambda: search(qapp, window, query(tmp_path, "full.png")))
    assert switch(window, "arms").isEnabled() and caption.isHidden()

    # a chosen part that a smaller input cannot do without: kept as chosen, but it counts
    rescored(qapp, window, lambda: switch(window, "arms").click())
    assert not switch(window, "legs").isEnabled() and caption.text() == NOT_BOTH
    asked = watch_scores(window, monkeypatch)
    rescored(qapp, window, lambda: search(qapp, window, query(tmp_path, "waist2.png", hide_legs=True)))
    assert not switch(window, "arms").isChecked() and switch(window, "arms").isEnabled()
    assert caption.text() == EVERY_PART_COUNTS
    assert asked[-1] is window._analysis.people[0]


def test_without_an_input_arms_and_legs_cannot_both_be_off(qapp, build):  # noqa: F811
    window = build()
    switch(window, "legs").click()
    assert not switch(window, "arms").isEnabled() and switch(window, "head").isEnabled()
    assert window.controls.search.parts_caption.text() == NOT_BOTH


def test_show_only_chips_and_their_counts(qapp, tmp_path, ready, monkeypatch):
    window = ready
    search(qapp, window, query(tmp_path))
    chips = window.controls.search.facing_chips
    counts = facing_counts(window.ranked_seen[-1].ranked, ViewFilters())
    assert {g: c.count() for g, c in chips.items()} == counts
    assert counts == {"front": 1, "three_quarter": 4, "profile": 1, "back": 0}
    asked = watch_scores(window, monkeypatch)
    chips["profile"].click()
    assert names(window) == ["p90.png"]
    assert chips["front"].count() == 1  # picking one group leaves the others' counts
    chips["front"].click()
    assert sorted(names(window)) == ["front.png", "p90.png"]
    window.controls.search.legs_chip.click()
    assert chips["three_quarter"].count() == 3  # not the waist-up reference
    assert asked == []  # filtering only


def test_the_empty_page_offers_reset_options(qapp, tmp_path, ready, monkeypatch):
    window = ready
    search(qapp, window, query(tmp_path))
    rescored(qapp, window, lambda: want(window, "front"))
    window.controls.search.facing_chips["back"].click()
    results = window.results
    assert results.stack.currentIndex() == 0
    assert results.empty.text() == "No match passes the options: only back."
    assert not results.empty_button.isHidden() and results.empty_button.text() == "Reset options"
    asked = watch_scores(window, monkeypatch)
    signals = []
    window.controls.changed.connect(lambda: signals.append("changed"))
    window.controls.filters_changed.connect(lambda: signals.append("filters"))
    rescored(qapp, window, results.empty_button.click)
    assert signals == ["changed", "filters"] and len(asked) == 1
    assert window.controls.search.is_default() and results.stack.currentIndex() == 1
    assert len(names(window)) == len(REFS)


def _result(ranked, **groups) -> RankResult:
    return RankResult("L", "fake-v1", {}, 2, 2, 0.0, ranked=ranked, groups=groups)


def test_the_empty_texts(qapp):
    panel = ResultsPanel()
    panel.set_parts_left_out(True)
    panel.set_result(_result([], not_enough_body=[GroupEntry("a.png", "a")]))
    assert panel.empty.text() == PARTS_TOO_LITTLE and not panel.empty_button.isHidden()
    panel.set_parts_left_out(False)
    panel.set_result(_result([], not_enough_body=[GroupEntry("a.png", "a")]))
    assert panel.empty.text().startswith("Not enough of the body") and panel.empty_button.isHidden()
    entry = RankedEntry("a.png", "a", 40.0, 40.0, 40.0, 0.0, False, 6, False, None, 0.0, 1, None)
    panel.set_result(_result([entry]))
    panel.set_filters(ViewFilters(min_score=90, min_limbs=8), 200)  # the score alone empties it
    assert panel.empty.text() == "No match at or above 90" and panel.empty_button.isHidden()
    panel.set_filters(ViewFilters(min_limbs=8, legs_in_frame=True), 200)
    assert panel.empty.text() == "No match passes the options: legs in frame, at least 8 limbs."


def test_folded_summary_and_reset(qapp, tmp_path, ready):
    window = ready
    search(qapp, window, query(tmp_path))
    panel = window.controls.search
    rescored(qapp, window, lambda: want(window, "profile_right"))
    rescored(qapp, window, lambda: switch(window, "legs").click())
    panel.legs_chip.click()
    assert panel.summary.text() == "Facing wanted: profile, toward image right · Legs left out · Legs in frame"
    assert not panel.reset_button.isHidden()
    panel.toggle_button.click()
    assert panel.summary.isHidden() and panel.reset_button.isHidden()
    panel.toggle_button.click()
    rescored(qapp, window, panel.reset_button.click)
    assert panel.is_default() and panel.summary.isHidden() and panel.reset_button.isHidden()


@pytest.mark.parametrize("new", [False, True])
def test_a_row_of_results_stays_in_the_smallest_window(qapp, tmp_path, ready, new):
    window = ready
    window.switch_look(new)
    window.resize(1100, 700)
    search(qapp, window, query(tmp_path))
    controls = window.controls
    controls.search.toggle_button.click()
    settle(qapp, 0.2)
    assert window.results.grid.height() >= tile_size().height()
    assert controls.compact and controls.pose_slider.isHidden()  # the options take their place
    controls.search.toggle_button.click()
    settle(qapp, 0.2)
    assert not controls.compact and controls.pose_slider.isVisibleTo(window)
    assert controls.header.isVisibleTo(window) is (not new)


def test_switching_looks_keeps_the_options(qapp, tmp_path, ready):
    window = ready
    search(qapp, window, query(tmp_path))
    panel = window.controls.search
    panel.toggle_button.click()
    rescored(qapp, window, lambda: want(window, "profile_right"))
    panel.facing_chips["profile"].click()
    shown = names(window)
    for new in (True, False, True):
        window.switch_look(new)
        settle(qapp, 0.2)
        assert panel.expanded() and panel.body.isVisibleTo(window)
        assert window.controls.query_options().facing == "profile_right"
        assert panel.facing_chips["profile"].isChecked() and names(window) == shown
        assert panel.facing_chips["profile"].count() == 1
        assert panel.toggle_button.height() == theme.CONTROL_SM


def test_every_option_is_reached_with_tab(qapp, tmp_path, ready):
    window = ready
    search(qapp, window, query(tmp_path))
    panel = window.controls.search
    panel.toggle_button.click()
    settle(qapp, 0.1)
    wanted = [panel.facing_combo, *panel.part_switches.values(), *panel.facing_chips.values(),
              panel.legs_chip, panel.arms_chip, panel.limbs_spin]
    chain, widget = [], panel.toggle_button.nextInFocusChain()
    while widget is not panel.toggle_button:
        if widget.focusPolicy() & Qt.FocusPolicy.TabFocus and widget.isVisible():
            chain.append(widget)
        widget = widget.nextInFocusChain()
    assert [w for w in chain if w in wanted] == wanted
    assert all(w.accessibleName() for w in wanted)


def test_the_options_are_saved_and_read_back(qapp, tmp_path, ready, build):  # noqa: F811
    window = ready
    want(window, "back_three_quarter_left")
    switch(window, "head").click()
    panel = window.controls.search
    panel.facing_chips["profile"].click()
    panel.facing_chips["back"].click()
    panel.arms_chip.click()
    panel.limbs_spin.setValue(4)
    window.controls.flush()
    loaded, warnings = settings_module.load(window.data_dir)
    assert not warnings
    assert (loaded.facing_wanted, loaded.ignore_parts, loaded.show_facings) == (
        "back_three_quarter_left", ["head"], ["back", "profile"])
    assert (loaded.arms_in_frame, loaded.legs_in_frame, loaded.min_limbs) == (True, False, 4)
    loaded.engine, loaded.device = "fake", "cpu"
    second = build(settings=loaded)
    assert second.controls.query_options() == window.controls.query_options()
    assert second.controls.view_filters() == window.controls.view_filters()
    assert not second.controls.search.summary.isHidden()


@pytest.mark.parametrize("key, value", [
    ("facing_wanted", "sideways"), ("facing_wanted", 3), ("ignore_parts", ["tail"]),
    ("ignore_parts", "arms"), ("ignore_parts", ["legs", "arms"]), ("ignore_parts", [["arms"]]),
    ("show_facings", ["side"]), ("legs_in_frame", 1), ("arms_in_frame", "yes"),
    ("min_limbs", 11), ("min_limbs", -1),
])
def test_bad_saved_options_fall_back(key, value):
    loaded, warnings = settings_module.from_mapping({key: value})
    assert getattr(loaded, key) == getattr(settings_module.Settings(), key)
    assert len(warnings) == 1 and key in warnings[0]
    assert key not in settings_module.to_mapping(loaded)
