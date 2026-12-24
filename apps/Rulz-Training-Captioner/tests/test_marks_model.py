"""Review marks in the image list (model.py): what they hide, when they go, and that they outlive the window."""
import os
import sqlite3
import subprocess
import sys
import threading
import time

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from captioner import config, marks, model as model_mod
from captioner.model import ERROR, CheckedRole, FilterProxy, ImageModel, ReviewRole

FINE = "A woman in a red coat stands on a wet street at night."
CUT = "A woman stands in a field. She is holding a"
APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(autouse=True, params=["direct", "thread"])
def models(tmp_path, monkeypatch, request):
    if request.param == "thread":
        monkeypatch.setattr(model_mod, "MARKS_DIRECT", -1)
    monkeypatch.setattr(config, "APP_DIR", tmp_path / "app")
    monkeypatch.setattr(marks, "TIMEOUT", 0.02)
    monkeypatch.setattr(model_mod, "MARKS_RETRY_MS", 20)
    made = []
    yield made
    for m in made:
        m.close_marks()


def _until(what, seconds=10):
    end = time.monotonic() + seconds
    while not what():
        assert time.monotonic() < end, "timed out"
        QApplication.processEvents()
        time.sleep(0.002)


def _read(m):
    _until(lambda: all("mark" in it for it in m.items))


@pytest.fixture
def make(tmp_path, models):
    def make(captions=None, store=None, wait=True):
        """A list of 0.png, 1.png… with these captions (None: no caption file); without any, what is there now."""
        for i, c in enumerate(captions or ()):
            (tmp_path / f"{i}.png").write_bytes(b"")
            if c is not None:
                (tmp_path / f"{i}.txt").write_text(c, encoding="utf-8")
        m = ImageModel(store)
        models.append(m)
        m.add_paths([str(p) for p in tmp_path.glob("*.png")])
        if wait:
            _read(m)
            m.recheck()
        return m
    return make


def _issues(m, row):
    return [c for c, _ in m.items[row].get("issues", ())]


def _checked(m):
    rows = [r for r in range(len(m.items)) if m.checked(r)]
    assert m.checked_count() == len(rows)
    return rows


def _consistent(m):
    """The counts kept up to date are what a full look gives."""
    before = m.review, m.problems, m.checked_count()
    m.recheck()
    assert before == (m.review, m.problems, m.checked_count())


# ---------------------------------------------------------------- what a mark is
def test_any_caption_can_be_marked_but_not_an_empty_one(make):
    m = make([FINE, CUT, None, "  "])
    told = []
    m.stats_changed.connect(lambda: told.append(m.checked_count()))
    assert m.mark_checked([0, 1, 2, 3, 1]) == 2
    assert _checked(m) == [0, 1] and m.review == 0 and m.problems == {} and told[-1] == 2
    assert [m.data(m.index(r), CheckedRole) for r in range(3)] == [True, True, False]
    assert "Marked as checked" in m.data(m.index(0), Qt.ToolTipRole)
    _consistent(m)
    assert m.mark_checked([2]) == m.mark_checked([]) == m.unmark_checked([]) == 0


def test_a_mark_hides_only_the_problems_that_were_showing(make):
    m = make([CUT, FINE])
    m.mark_checked([0, 1])
    m.set_review_options(words=["woman"])
    m.recheck()
    assert _issues(m, 0) == ["word"] and _issues(m, 1) == ["word"] and m.problems == {"word": 2}
    assert _checked(m) == [0, 1]
    m.mark_checked([0])  # the first problem stays hidden, the new one is hidden now too
    assert _issues(m, 0) == [] and m.review == 1
    _consistent(m)
    m.set_review_options(limit=5)
    m.recheck()
    assert _issues(m, 0) == ["toolong"]  # counts like any other


def test_a_problem_of_a_switched_off_check_is_not_hidden_later(make):
    m = make([CUT])
    m.set_review_options(skip=["cut"])
    m.recheck()
    m.mark_checked([0])
    m.set_review_options()
    m.recheck()
    assert _issues(m, 0) == ["cut"]


def test_a_changed_message_of_the_same_problem_stays_hidden(make):
    same = "a red dog on a green field"
    m = make([same, same, FINE])
    m.mark_checked([0])
    m.set_caption(2, same)
    m.recheck()
    assert _issues(m, 0) == [] and "2 other" in m.items[1]["issues"][0][1]


def test_marking_right_after_typing_uses_the_problems_of_the_new_text(make):
    m = make([CUT, FINE])
    m.set_caption(0, "Sure, here is a caption: a cat.")  # the check has not come to it yet
    m.mark_checked([0])
    assert _issues(m, 0) == [] and m.items[0]["ok_codes"] == {"preamble"}
    _consistent(m)


def test_marking_works_while_the_check_is_still_looking(make, monkeypatch):
    monkeypatch.setattr(model_mod, "LOOK_SLICE", -1.0)
    m = make([CUT] * 6)
    m.set_review_options(words=["field"])
    m.mark_checked([5])
    assert m._review_timer.isActive() and m.items[5]["ok_codes"] == {"cut", "word", "duplicate"}
    m.recheck()
    assert _issues(m, 5) == [] and m.review == 5


def test_a_failed_image_stays_for_review(make):
    m = make([CUT])
    m.set_status(m.items[0]["path"], ERROR)
    m.recheck()
    m.mark_checked([0])
    assert m.review == 1 and m.problems == {} and _checked(m) == [0]
    _consistent(m)


def test_text_that_could_not_be_saved_is_not_marked(make):
    m = make([FINE])
    m.items[0]["unsaved"] = "typed"
    assert m.mark_checked([0]) == 0 and _checked(m) == []


def test_cut_off_by_the_token_limit_is_hidden(make):
    m = make([FINE])
    m.mark_cut_off(m.items[0]["path"])
    m.mark_checked([0])
    m.recheck()
    assert _issues(m, 0) == [] and m.data(m.index(0), ReviewRole) == ""


# ---------------------------------------------------------------- when it goes, and comes back
def test_a_changed_caption_loses_the_mark_and_undo_brings_it_back(make):
    m = make([CUT, None])
    m.mark_checked([0])
    m.set_caption(0, CUT + " hat")
    assert _checked(m) == []
    m.recheck()
    assert _issues(m, 0) == ["cut"]
    m.undo()
    assert _checked(m) == [0]
    m.recheck()
    assert _issues(m, 0) == []
    m.redo()
    assert _checked(m) == []
    m.set_caption(1, "a cat")
    m.mark_checked([1])
    m.undo()  # its caption file goes
    assert _checked(m) == [] and not m.items[1]["has_file"]
    m.redo()
    assert _checked(m) == [1]


def test_undo_does_not_bring_back_a_mark_that_is_not_stored_any_more(make):
    m = make([FINE, FINE + " Rain."])
    m.mark_checked([0, 1])
    m.set_caption(0, "a dog")
    m.mark_checked([0])  # the newer mark took its place
    m.undo()
    assert _checked(m) == [1]
    m.set_caption(1, "a dog too")
    assert m.unmark_checked([1]) == 0
    m.undo()
    assert _checked(m) == []


def test_restore_and_another_program(make):
    m = make([FINE])
    m.mark_checked([0])
    m.show_caption(0, "written elsewhere")
    assert _checked(m) == []
    m.show_caption(0, FINE + "\n")  # the same caption, as it is saved
    assert _checked(m) == [0]
    m.set_caption(0, "a dog")
    assert m.put_back(0, FINE, True, "a dog", True) == "" and _checked(m) == [0]


def test_unmark_shows_the_problems_again(make):
    m = make([CUT, FINE])
    m.mark_checked([0, 1])
    assert m.unmark_checked([0, 1]) == 2
    assert _checked(m) == [] and _issues(m, 0) == ["cut"] and m.review == 1
    _consistent(m)
    m.close_marks()
    assert _checked(make()) == []


def test_removed_and_cleared_images_are_not_counted(make):
    m = make([CUT, FINE, FINE + " Rain."])
    m.mark_checked([0, 1, 2])
    m.remove_rows([1])
    assert _checked(m) == [0, 1]
    m.clear()
    assert m.checked_count() == 0 and m.problems == {}
    m.add_paths([str(p) for p in sorted((config.APP_DIR.parent).glob("*.png"))])
    _read(m)  # the marks were never taken away
    assert _checked(m) == [0, 1, 2]


def test_images_that_share_a_caption_file_have_their_own_marks(make, tmp_path):
    m = make([FINE])
    (tmp_path / "0.jpg").write_bytes(b"")
    m.add_paths([str(tmp_path / "0.jpg")])
    _read(m)
    m.mark_checked([0, 1])
    m.set_caption(0, "a dog")
    m.close_marks()
    m = make()
    m.add_paths([str(tmp_path / "0.jpg")])
    _read(m)
    assert _checked(m) == []  # the file they share has another caption now


# ---------------------------------------------------------------- the store
def test_marks_survive_a_restart_and_go_with_a_changed_file(make, tmp_path):
    m = make([CUT, FINE, FINE + " Rain."])
    m.mark_checked([0, 1])
    assert m.close_marks() and m.close_marks()  # at once: nothing waited for
    (tmp_path / "1.txt").write_text("changed by a trainer", encoding="utf-8")
    m = make()
    assert _checked(m) == [0] and _issues(m, 0) == [] and m.review == 0
    m.set_review_options(words=["field"])
    m.recheck()
    assert _issues(m, 0) == ["word"]
    assert not [p for p in os.listdir(tmp_path) if not p.endswith((".png", ".txt")) and p != "app"]


class Slow(marks.Marks):
    """A store whose reads wait until they are let through."""

    def __init__(self):
        super().__init__()
        self.go = threading.Event()

    def get_many(self, paths):
        found = super().get_many(paths)
        assert self.go.wait(10)
        return found


def test_a_late_answer_is_matched_by_path_and_caption(make, tmp_path, monkeypatch):
    monkeypatch.setattr(model_mod, "MARKS_DIRECT", -1)
    m = make([CUT, FINE, FINE + " Rain.", "a dog", "a cat"])
    m.mark_checked(range(5))
    m.close_marks()
    store = Slow()
    m = make(store=store, wait=False)
    m.recheck()
    assert _issues(m, 0) == ["cut"] and _checked(m) == []
    m.remove_rows([0])            # rows move: 1, 2, 3, 4 left
    m.set_caption(0, "typed since")
    m.set_caption(1, "")
    m.set_caption(1, FINE + " Rain.")
    m.unmark_checked([2])         # before the answer: it must not bring the mark back
    store.go.set()
    _read(m)
    assert [m.items[r]["caption"] for r in _checked(m)] == [FINE + " Rain.", "a cat"]
    m.undo()
    m.undo()
    m.undo()
    assert [m.items[r]["caption"] for r in _checked(m)] == [FINE, FINE + " Rain.", "a cat"]
    m.close_marks()
    assert len(_checked(make())) == 4  # all but the one unmarked


def test_a_busy_file_is_tried_again(make, tmp_path):
    m = make([CUT, FINE])
    m.mark_checked([0])
    m.close_marks()
    con = sqlite3.connect(config.APP_DIR / "marks.sqlite3", isolation_level=None)
    con.execute("BEGIN EXCLUSIVE")
    store = marks.Marks()
    m = make(store=store, wait=False)
    m.mark_checked([1])
    _until(lambda: m._marks_again or m._marks_timer.isActive())
    assert _checked(m) == [1] and "mark" not in m.items[0]
    con.execute("COMMIT")
    con.close()
    _read(m)
    _until(lambda: not store.pending)
    assert _checked(m) == [0, 1] and store.problem is None


def test_a_file_that_stays_busy_is_told_in_the_end(make, monkeypatch):
    m = make([FINE])
    m.close_marks()
    said = []
    con = sqlite3.connect(config.APP_DIR / "marks.sqlite3", isolation_level=None)
    con.execute("BEGIN EXCLUSIVE")
    m = make(wait=False)
    m.marks_problem.connect(said.append)
    _until(lambda: m._marks_again)
    m._marks_again = [(asked, 1) for asked, _ in m._marks_again]
    _until(lambda: said)
    con.close()
    assert len(said) == 1 and "another window" in said[0]


def test_a_problem_with_the_file_is_told_once(make):
    config.APP_DIR.mkdir()
    (config.APP_DIR / "marks.sqlite3").write_bytes(b"not a database, but long enough to be looked at " * 50)
    m = make([])
    said = []
    m.marks_problem.connect(said.append)
    (config.APP_DIR.parent / "0.png").write_bytes(b"")
    (config.APP_DIR.parent / "0.txt").write_text(FINE)
    m.add_paths([str(config.APP_DIR.parent / "0.png")])
    _until(lambda: said)
    m.mark_checked([0])
    _read(m)
    assert m.close_marks() and len(said) == 1 and "damaged" in said[0]
    assert _checked(make()) == [0]


def test_marks_are_written_when_the_program_ends_at_once(make, tmp_path):
    make([FINE]).close_marks()
    code = ("import sys; from PySide6.QtWidgets import QApplication; app = QApplication([])\n"
            "from captioner.model import ImageModel\n"
            "m = ImageModel(); m.add_paths([sys.argv[1]]); m.mark_checked([0])")
    env = dict(os.environ, RULZ_CAPTIONER_DIR=str(config.APP_DIR), QT_QPA_PLATFORM="offscreen")
    r = subprocess.run([sys.executable, "-c", code, str(tmp_path / "0.png")], env=env, cwd=APP, capture_output=True,
                       text=True, timeout=60)
    assert r.returncode == 0 and not r.stderr, r.stderr
    assert _checked(make()) == [0]


def test_marks_set_after_closing_still_show(make):
    m = make([CUT])
    m.close_marks()
    assert m.mark_checked([0]) == 1 and _checked(m) == [0] and m.unmark_checked([0]) == 1
    assert m.add_entries([{"path": "x.png", "caption": "", "has_file": False, "status": "idle"}]) == 1


# ---------------------------------------------------------------- the filter
def test_unchecked_filter_follows_the_marks(make):
    m = make([CUT, None, FINE])
    p = FilterProxy()
    p.setSourceModel(m)
    p.set_filter(mode="unchecked")
    assert p.shown_rows() == [0, 2]
    m.mark_checked([0])
    assert p.shown_rows() == [2]
    m.unmark_checked([0])
    m.set_caption(1, "a cat")
    assert p.shown_rows() == [0, 1, 2]


def test_marking_many_scattered_images(make, tmp_path):
    m = make([FINE])
    m.add_entries([{"path": str(tmp_path / f"n{i}.png"), "caption": f"a cat, number {i}", "has_file": True,
                    "status": "idle"} for i in range(1000)])
    p = FilterProxy()
    p.setSourceModel(m)
    p.set_filter(mode="unchecked")
    told = []
    m.dataChanged.connect(lambda a, b, roles: told.append((a.row(), b.row())))
    m.mark_checked(range(1, 1001, 2))
    assert told[-1] == (1, 999) and len(told) <= 2
    assert p.shown_rows() == list(range(0, 1001, 2))


def test_a_slow_disk_moves_the_marks_to_the_thread(make, monkeypatch):
    m = make([FINE])
    m._marks_slow = False
    monkeypatch.setattr(model_mod, "MARKS_SLOW", -1)
    m.mark_checked([0])
    if model_mod.MARKS_DIRECT > 0:
        assert m._marks_slow and m._marks_last is None
    m.unmark_checked([0])
    assert m._marks_last is not None
    m.close_marks()
    assert _checked(make()) == []
