"""Two small flaws: the new look's left cards were cut behind the column's scroll bar, and the
library's source list cut the last folder's name in its middle."""

from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QFontMetrics
from PySide6.QtWidgets import QStyle, QStyleOptionViewItem

from posematch.engine.fake import make_fake_image
from posematch.ui import theme
from posematch.ui.new import layout as new_layout
from qtutil import settle
from test_ui_flow import build, create_library, windows  # noqa: F401 - the fixtures, used by name


# -- the new look's left column -----------------------------------------------------------------


def right_edge(widget, inside) -> int:
    return widget.mapTo(inside, QPoint(0, 0)).x() + widget.width()


def card_width(window) -> int:
    narrow = window.width() < new_layout.NARROW_BELOW
    return theme.px(new_layout.LEFT_WIDTH_NARROW if narrow else new_layout.LEFT_WIDTH)


@pytest.mark.parametrize("page", (75, 90, 110))
@pytest.mark.parametrize("width", (1280, 1440, 1920))
def test_the_left_cards_keep_their_width_with_and_without_the_scroll_bar(qapp, build, page, width):
    window = build()
    window.set_page_size(page)
    window.switch_look(True)
    seen = set()
    results_left = set()
    for least in (2000, 0):  # a column that has to scroll, then one that does not
        window.library_panel.setMinimumHeight(least)
        window.resize(width, 1500)
        settle(qapp)
        left = window.ui.left
        seen.add(left.verticalScrollBar().isVisible())
        for card in (window.input_panel, window.library_panel):
            assert card.width() == card_width(window), (least, card.width())
            assert right_edge(card, left.viewport()) <= left.viewport().width()
        results_left.add(window.results.mapTo(window, QPoint(0, 0)).x())
    assert seen == {True, False}  # both cases were really measured
    assert len(results_left) == 1
    # the results start where they did: the rail, the page's padding, the cards and one gap
    assert results_left.pop() == (theme.px(new_layout.RAIL_WIDTH) + theme.px(24) + card_width(window)
                                  + theme.px(24) + 1 + theme.px(20))


def test_a_card_as_wide_as_seen_with_windows_fonts_is_not_cut(qapp, build):
    # With the Windows fonts the Input card needs 297 px at 1280 and 90%; the viewport left 294.
    window = build()
    window.switch_look(True)
    window.resize(1280, 800)
    window.input_panel.setMinimumWidth(theme.px(330))  # 297: offscreen fonts are narrower
    settle(qapp)
    left = window.ui.left
    assert left.verticalScrollBar().isVisible()
    for card in (window.input_panel, window.library_panel):
        assert right_edge(card, left.viewport()) <= left.viewport().width()


# -- the library's source list ------------------------------------------------------------------


def drawn(sources, row: int = 0) -> tuple[str, int]:
    """What the list draws for a row, and the width it has for it."""
    index = sources.model().index(row, 0)
    option = QStyleOptionViewItem()
    option.initFrom(sources)
    option.font = sources.font()
    option.fontMetrics = QFontMetrics(sources.font())
    option.widget = sources
    option.rect = sources.visualRect(index)
    option.features |= QStyleOptionViewItem.ViewItemFeature.HasDisplay
    option.text = index.data(Qt.ItemDataRole.DisplayRole)
    style = sources.style()
    area = style.subElementRect(QStyle.SubElement.SE_ItemViewItemText, option, sources)
    width = area.width() - 2 * (style.pixelMetric(QStyle.PixelMetric.PM_FocusFrameHMargin, option, sources) + 1)
    sources.itemDelegate().initStyleOption(option, index)
    return option.fontMetrics.elidedText(option.text, sources.textElideMode(), width), width


def library_at(qapp, window, folder: Path):
    folder.mkdir(parents=True)
    make_fake_image(folder / "a.png", 0)
    create_library(qapp, window, folder)
    settle(qapp)
    return window.library_panel.sources


@pytest.mark.parametrize("new", (False, True))
def test_the_source_list_keeps_the_last_folders_name_whole(qapp, tmp_path, build, new):
    window = build()
    window.resize(1280, 800)
    if new:
        window.switch_look(True)
    folder = tmp_path / "Reference photos of poses for the studio" / "Standing and waving" / "Poses"
    sources = library_at(qapp, window, folder)
    shown, _width = drawn(sources)
    assert shown.startswith("Folder: ") and shown.endswith("\\Poses (with subfolders)") and "…" in shown, shown
    # the whole path stays for the tooltip and for a screen reader
    item = sources.item(0)
    full = f"Folder: {folder} (with subfolders)"
    assert item.toolTip() == full and item.text() == full
    index = sources.model().index(0, 0)
    assert index.data(Qt.ItemDataRole.AccessibleTextRole) in (None, full)


def test_a_long_last_name_keeps_whole_while_it_fits_and_is_cut_only_when_it_cannot(qapp, tmp_path, build):
    window = build()
    window.resize(1280, 800)
    window.switch_look(True)
    name = "Poses from the spring shoot"
    sources = library_at(qapp, window, tmp_path / "Reference photos" / name)
    shown, _width = drawn(sources)
    assert f"\\{name}" in shown, shown

    endless = "Start " + "very long folder name " * 4 + "end"
    window.library_panel._remove_library("Poses")
    qapp.processEvents()
    from qtutil import pump

    pump(qapp, lambda: not window.library_panel.removing, what="the removal")
    sources = library_at(qapp, window, tmp_path / "x" / endless)
    shown, width = drawn(sources)
    # alone, with its start and its end
    assert shown.startswith("…\\Start") and shown.endswith("end") and QFontMetrics(sources.font()).horizontalAdvance(shown) <= width, shown
    assert sources.item(0).toolTip().endswith(f"{endless} (with subfolders)")


@pytest.mark.parametrize("path, expected", [
    ("R:\\Pictures\\Poses", "Folder: R:\\…\\Poses (with subfolders)"),
    ("\\\\server\\share\\photos\\Poses", "Folder: \\\\server\\…\\Poses (with subfolders)"),
    ("/home/me/pictures/Poses", "Folder: /home/…/Poses (with subfolders)"),
    ("R:\\Poses", "…\\Poses (with subfolders)"),
    ("R:\\Pictures\\Poses\\", "Folder: R:\\…\\Poses\\ (with subfolders)"),
])
def test_how_a_long_source_line_is_shortened(path, expected):
    from posematch.ui.library_panel import _short_source

    fits = lambda line: len(line) <= len(expected)  # noqa: E731
    assert _short_source("Folder: ", path, " (with subfolders)", fits) == expected
