"""Sorting the grid by fixed ranks, and the filter on one problem (model.py)."""
import pytest
from PySide6.QtCore import QItemSelectionModel, QPersistentModelIndex

from captioner import config, model as model_mod, preview_window
from captioner.model import ERROR, FilterProxy, ImageModel, sort_key

FINE = "A woman in a red coat stands on a wet street at night."
CUT = "A woman stands in a field. She is holding a"
CHAT = "Sure, here is a caption: a cat."


@pytest.fixture
def make(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "APP_DIR", tmp_path / "app")
    made = []

    def make(images):
        """(model, proxy) of these (name, caption)."""
        m, p = ImageModel(), FilterProxy()
        p.setSourceModel(m)
        made.append(m)
        add(m, images)
        return m, p

    def add(m, images):
        for name, caption in images:
            f = tmp_path / f"{name}.png"
            f.parent.mkdir(exist_ok=True)
            f.write_bytes(b"")
            if caption:
                f.with_suffix(".txt").write_text(caption, encoding="utf-8")
            m.add_entries(model_mod.load_entries([str(f)]))
    make.add = add
    yield make
    for m in made:
        m.close_marks()


def _shown(p):
    m = p.sourceModel()
    return [m.data(m.index(r))[:-4] for r in p.shown_rows()]


LIST = [("b/img10", "three words here"), ("a/x", ""), ("b/img2", "a"), ("a/img1", "two words")]


def test_each_order(make):
    m, p = make(LIST)
    assert _shown(p) == ["img10", "x", "img2", "img1"] and p.order == "added"
    p.apply_order("name")
    assert [m.items[r]["path"] for r in p.shown_rows()] == sorted((it["path"] for it in m.items), key=sort_key)
    assert _shown(p) == ["img1", "x", "img2", "img10"]
    p.apply_order("length")
    assert _shown(p) == ["x", "img2", "img1", "img10"]
    p.apply_order("length", reverse=True)
    assert _shown(p) == ["img10", "img1", "img2", "x"] and p.reverse
    p.apply_order("name", reverse=True)  # only the length has a reverse
    assert _shown(p) == ["img1", "x", "img2", "img10"] and not p.reverse
    p.apply_order("added")
    assert _shown(p) == ["img10", "x", "img2", "img1"]
    with pytest.raises(ValueError):
        p.apply_order("size")
    assert p.order == "added" and [m.index_of[it["path"]] for it in m.items] == [0, 1, 2, 3]


def test_problem_order_is_failed_then_the_checks_order_then_the_rest(make):
    m, p = make([("0", FINE), ("1", CHAT), ("2", "a cat"), ("3", CUT), ("4", "a dog"), ("5", CHAT + " Two.")])
    m.items[4]["status"] = ERROR
    p.apply_order("problem")  # the check had not run yet
    assert _shown(p) == ["4", "3", "1", "5", "0", "2"]
    m.mark_checked([3])
    assert _shown(p) == ["4", "3", "1", "5", "0", "2"]
    p.sort_again()
    assert _shown(p) == ["4", "1", "5", "0", "2", "3"]


def test_cards_stay_where_they_are_until_sorted_again(make):
    m, p = make([("0", "a"), ("1", "a cat"), ("2", "a cat here")])
    p.apply_order("length")
    m.set_caption(0, "the longest caption of them all")
    m.recheck()
    m.set_status(m.items[1]["path"], ERROR)
    p.refilter()
    assert _shown(p) == ["0", "1", "2"]
    p.sort_again()
    assert _shown(p) == ["1", "2", "0"]
    m.undo()
    assert _shown(p) == ["1", "2", "0"]


def test_new_images_go_to_the_end_also_after_removals_and_clear(make):
    m, p = make([("0", "a long caption"), ("1", "a"), ("2", "a cat")])
    p.apply_order("length")
    m.remove_rows([0])
    make.add(m, [("3", "b"), ("4", "")])
    assert _shown(p) == ["1", "2", "3", "4"]
    p.sort_again()
    assert _shown(p) == ["4", "1", "3", "2"]
    p.apply_order("added")
    assert _shown(p) == ["1", "2", "3", "4"]
    p.apply_order("length")
    m.clear()
    make.add(m, [("5", "a cat"), ("6", "a")])
    assert _shown(p) == ["5", "6"]
    p.sort_again()
    assert _shown(p) == ["6", "5"]


def test_filters_keep_the_order(make):
    m, p = make([("0", "a cat here"), ("1", ""), ("2", "a cat"), ("3", "a")])
    p.apply_order("length")
    p.set_filter(mode="captioned")
    assert _shown(p) == ["3", "2", "0"]
    m.set_caption(1, "a caption longer than the others")  # it comes in at its place: it was the shortest
    assert _shown(p) == ["1", "3", "2", "0"]
    p.set_filter(mode="missing")
    p.set_filter(mode="all")
    assert _shown(p) == ["1", "3", "2", "0"] and p.in_shown_order([0, 2, 3]) == [3, 2, 0]
    p.set_filter(text="here")
    assert p.in_shown_order([3, 2, 0]) == [0, 2, 3]  # shown first, then the others


def test_a_selection_keeps_its_images(make):
    m, p = make([("0", "a cat here"), ("1", "a cat"), ("2", "a")])
    sm = QItemSelectionModel(p)
    sm.setCurrentIndex(p.index(0, 0), QItemSelectionModel.Select)
    kept = QPersistentModelIndex(p.index(0, 0))
    for order in ("length", "length", "added"):
        p.apply_order(order)
        assert [p.mapToSource(i).row() for i in sm.selectedIndexes()] == [0]
        assert p.mapToSource(sm.currentIndex()).row() == 0
    assert kept.row() == 0


def test_sorting_again_sorts_once(make):
    m, p = make([(str(i), "x" * (9 - i)) for i in range(9)])
    p.apply_order("length")
    done = []
    p.layoutChanged.connect(lambda: done.append(1))
    m.set_caption(8, "the longest of all")
    p.sort_again()
    assert len(done) == 1 and _shown(p) == ["7", "6", "5", "4", "3", "2", "1", "0", "8"]


def test_the_preview_steps_in_the_shown_order(make):
    m, p = make([("0", "a cat here"), ("1", "a"), ("2", "a cat")])
    p.apply_order("length")
    w = preview_window.PreviewWindow(m, p, 0)
    try:
        seen = [m.index_of[w.path]]
        for _ in range(2):
            w.step(1)
            seen.append(m.index_of[w.path])
        assert seen == [1, 2, 0]
    finally:
        w.close()
        w.deleteLater()


def test_filter_on_one_problem(make):
    m, p = make([("0", FINE), ("1", CHAT), ("2", CUT), ("3", ""), ("4", "I'm sorry, I can't. Let me know if you like.")])
    m.items[3]["status"] = ERROR
    m.recheck()
    assert list(m.problems.items()) == [("cut", 1), ("refusal", 1), ("preamble", 2)]
    p.set_filter(mode="review")
    assert p.shown_rows() == [1, 2, 3, 4]
    p.set_filter(reason="preamble")
    assert p.shown_rows() == [1, 4]
    m.mark_checked([1, 4])
    assert p.shown_rows() == [] and m.problems == {"cut": 1}
    p.set_filter(mode="all")  # only counts under Needs review
    assert len(p.shown_rows()) == 5
    p.set_filter(mode="review", reason="")
    assert p.shown_rows() == [2, 3]
