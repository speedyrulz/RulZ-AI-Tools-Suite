"""People cleanup on the People page (offscreen): the "Same person?" card, the Faces tab's "Least alike first", the
split view and the button to the Unsorted faces page (2.9.0). The faces are made up, as in test_people_cleanup."""
import sys
import threading
import types

import pytest
from PySide6.QtCore import QPoint, QPointF, Qt, QThreadPool
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QPushButton, QWidget

from rulz import clustering
from rulz.db import PersonGone
from rulz.ui import dialogs
from test_people_cleanup import Look, add, group, pairs, person_of


def _settle(qapp):
    """Every background query has run and its answer has arrived (an answer can start the next one)."""
    for _ in range(3):
        assert QThreadPool.globalInstance().waitForDone(15000)
        qapp.processEvents()


@pytest.fixture
def window(qapp, data_dir, monkeypatch):
    monkeypatch.setenv("RULZ_THEME", "dark")
    from PySide6.QtCore import QTimer

    from rulz.ui import theme
    from rulz.ui.main_window import MainWindow

    theme.apply(qapp)
    win = MainWindow()
    win.show()
    yield win
    _settle(qapp)
    win.close()
    for t in win.findChildren(QTimer):
        t.stop()
    win.db.close()


def _people_page(qapp, window):
    window.data_changed()
    window.navigate(window.PEOPLE)
    window.people.back()
    _settle(qapp)
    return window.people


def _change(qapp, window):
    window.data_changed()
    _settle(qapp)


def _twins(db, look, who, sizes=(4, 3), names=(None, None)):
    """Two people who are really one: (ids)."""
    return tuple(group(db, look.faces(who, n), name)[0] for n, name in zip(sizes, names))


def _ids(db):
    return {p.id for p in db.people()}


def _steps(db):
    return [label for _, label in db.undo_steps()]


def _click(button):
    assert button.isVisible() and button.isEnabled(), button.text()
    button.click()


def _primaries(page: QWidget) -> list[str]:
    return [b.text() for b in page.findChildren(QPushButton) if b.property("primary") and b.isVisible()]


def _scanning(monkeypatch, window):
    monkeypatch.setattr(type(window.scanner), "running", property(lambda self: True))


def _asked(monkeypatch):
    """The threads merge_suggestions ran on, one entry a call."""
    threads, real = [], clustering.merge_suggestions

    def counted(db, *args):
        threads.append(threading.current_thread())
        return real(db, *args)

    monkeypatch.setattr(clustering, "merge_suggestions", counted)
    return threads


# ---- "Same person?" ------------------------------------------------------------------------------------------------
def test_card_asks_and_yes_merges_as_one_step_and_undo_asks_again(qapp, window, monkeypatch):
    db, look = window.db, Look(1)
    threads = _asked(monkeypatch)
    big, small = _twins(db, look, look.who(), sizes=(5, 3))
    other = group(db, look.faces(look.who(), 3))[0]
    card = _people_page(qapp, window).overview.same
    assert card.isVisible() and card.counter.text() == "1 of 1"
    assert threads and all(t is not threading.main_thread() for t in threads)
    assert [s.person_id for s in card.sides] == [big, small]  # the larger one first
    assert [sum(f.isVisible() for f in s.faces) for s in card.sides] == [5, 3]
    assert card.sides[0].count.text() == "5 photos"
    assert card.sides[0].accessibleName() == "Open Unnamed, 5 photos"
    assert _primaries(window.people.overview) == ["Yes, merge"]

    _click(card.yes_btn)
    assert not card.isVisible()  # at once, no more pairs
    _settle(qapp)
    assert _ids(db) == {big, other} and db.person(big).face_count == 8  # the one with more photos stays
    assert _steps(db) == ["Merge 2 people"]

    window.undo()
    _settle(qapp)
    assert _ids(db) == {big, small, other}
    assert card.isVisible() and card.counter.text() == "1 of 1" and (card.pair.a, card.pair.b) == (big, small)


def test_the_named_one_stays_and_shows_first(qapp, window):
    db, look = window.db, Look(2)
    unnamed, anna = _twins(db, look, look.who(), sizes=(6, 2), names=(None, "Anna"))
    card = _people_page(qapp, window).overview.same
    assert [s.person_id for s in card.sides] == [anna, unnamed]
    assert card.sides[0].name.text() == "Anna"
    _click(card.yes_btn)
    assert _ids(db) == {anna} and db.person(anna).face_count == 8
    assert _steps(db) == ["Merge 2 people into “Anna”"]


def test_two_names_ask_which_one_stays(qapp, window, monkeypatch):
    db, look = window.db, Look(3)
    anna, anne = _twins(db, look, look.who(), names=("Anna", "Anne"))
    card = _people_page(qapp, window).overview.same
    shown, answer = [], [False]
    monkeypatch.setattr(dialogs, "run", lambda dlg: shown.append(dlg.windowTitle()) or answer[0])
    _click(card.yes_btn)
    assert shown == ["Merge people"] and _ids(db) == {anna, anne} and card.isVisible()  # cancelled
    answer[0] = True
    _click(card.yes_btn)
    assert shown == ["Merge people"] * 2 and len(_ids(db)) == 1 and not card.isVisible()


def test_yes_asks_first_when_it_cannot_be_undone(qapp, window, monkeypatch):
    db, look = window.db, Look(4)
    both = set(_twins(db, look, look.who()))
    card = _people_page(qapp, window).overview.same
    monkeypatch.setattr(window, "_undo_blocked", lambda: "Undo is paused.")
    asked, answer = [], [False]
    monkeypatch.setattr(dialogs, "confirm", lambda parent, title, text, **k: asked.append(text) or answer[0])
    _click(card.yes_btn)
    assert len(asked) == 1 and "can't be undone" in asked[0] and _ids(db) == both
    answer[0] = True
    _click(card.yes_btn)
    assert len(_ids(db)) == 1


def test_no_is_remembered_and_the_next_pair_shows_at_once(qapp, window):
    db, look = window.db, Look(5)
    first = _twins(db, look, look.who(), sizes=(5, 4))
    second = _twins(db, look, look.who(), sizes=(3, 3))
    card = _people_page(qapp, window).overview.same
    assert card.counter.text() == "1 of 2"
    shown = (card.pair.a, card.pair.b)
    rest = next(p for p in (first, second) if set(p) != set(shown))
    _click(card.no_btn)
    assert (card.pair.a, card.pair.b) == tuple(sorted(rest)) and card.counter.text() == "2 of 2"  # no waiting
    assert pairs(db) and db.not_same_people() == {shown}
    assert _steps(db) == ["Say “Unnamed” and “Unnamed” are not the same person"]
    _settle(qapp)
    assert card.counter.text() == "2 of 2"

    window.undo()
    _settle(qapp)
    assert not pairs(db) and (card.pair.a, card.pair.b) == shown and card.counter.text() == "1 of 2"


def test_skip_and_close_save_nothing(qapp, window):
    db, look = window.db, Look(6)
    _twins(db, look, look.who(), sizes=(5, 4))
    _twins(db, look, look.who(), sizes=(3, 3))
    card = _people_page(qapp, window).overview.same
    skipped = (card.pair.a, card.pair.b)
    _click(card.skip_btn)
    assert (card.pair.a, card.pair.b) != skipped and card.counter.text() == "2 of 2"
    _change(qapp, window)
    assert (card.pair.a, card.pair.b) != skipped and card.counter.text() == "2 of 2"
    assert not _steps(db) and not pairs(db)

    _click(card.close_btn)
    assert not card.isVisible() and card.close_btn.accessibleName()
    _twins(db, look, look.who())
    _change(qapp, window)
    assert not card.isVisible()
    assert not _steps(db) and len(_ids(db)) == 6


def test_a_double_click_answers_one_pair(qapp, window):
    db, look = window.db, Look(14)
    for sizes in ((5, 4), (4, 3), (3, 2)):
        _twins(db, look, look.who(), sizes=sizes)
    card = _people_page(qapp, window).overview.same
    for button in (card.skip_btn, card.no_btn):
        before = card.counter.text()
        QTest.mouseClick(button, Qt.LeftButton)  # what Windows sends for a double click
        QTest.mouseDClick(button, Qt.LeftButton)
        QTest.mouseRelease(button, Qt.LeftButton)
        _settle(qapp)
        assert int(card.counter.text().split()[0]) == int(before.split()[0]) + 1
    assert len(_steps(db)) == 1


def test_a_pair_with_a_person_who_is_gone_drops_out(qapp, window, monkeypatch):
    db, look = window.db, Look(7)
    first = _twins(db, look, look.who(), sizes=(5, 4))
    second = _twins(db, look, look.who(), sizes=(3, 3))
    card = _people_page(qapp, window).overview.same
    assert {card.pair.a, card.pair.b} == set(first)
    _scanning(monkeypatch, window)  # no new list: the old one must cope
    db.ungroup_person(first[1])
    _change(qapp, window)
    assert {card.pair.a, card.pair.b} == set(second) and card.counter.text() == "1 of 1"
    db.set_hidden(second[0], True)
    _change(qapp, window)
    assert not card.isVisible()


def test_two_told_apart_since_the_list_was_made_are_not_asked_about(qapp, window, monkeypatch):
    db, look = window.db, Look(15)
    anna, other = _twins(db, look, look.who(), sizes=(7, 3), names=("Anna", None))
    card = _people_page(qapp, window).overview.same
    assert card.isVisible()
    _scanning(monkeypatch, window)  # no new list: the old one must cope
    faces = [r[0] for r in db.q("SELECT id FROM faces WHERE person_id=? LIMIT 2", (anna,))]
    db.split_person(anna, faces, other)  # as from the split view, opened from the card
    _change(qapp, window)
    assert not card.isVisible()


def test_a_yes_drops_the_pairs_it_has_just_told_apart(qapp, window):
    db, look = window.db, Look(16)
    who = look.who()
    a, b, c = (group(db, look.faces(who, n))[0] for n in (6, 5, 3))
    db.say_not_same(b, c)
    card = _people_page(qapp, window).overview.same
    assert card.counter.text() == "1 of 2"
    if {card.pair.a, card.pair.b} != {a, b}:
        _click(card.skip_btn)
    assert {card.pair.a, card.pair.b} == {a, b}
    _click(card.yes_btn)
    assert db.not_same_people() == {(a, c)} and not card.isVisible()  # at once, before the new list is in


def test_a_new_list_does_not_swap_the_two_on_the_card(qapp, window, monkeypatch):
    db, look = window.db, Look(17)
    _twins(db, look, look.who(), sizes=(5, 4))
    _twins(db, look, look.who(), sizes=(3, 3))
    card = _people_page(qapp, window).overview.same
    shown = (card.pair.a, card.pair.b)
    real = clustering.merge_suggestions
    monkeypatch.setattr(clustering, "merge_suggestions", lambda d, *args: real(d, *args)[::-1])
    _change(qapp, window)  # another one ranks first now; a click on "Yes, merge" must still mean the two looked at
    assert (card.pair.a, card.pair.b) == shown and card.counter.text() == "1 of 2"


def test_suggestions_are_not_worked_out_at_every_change_of_a_scan(qapp, window, monkeypatch):
    db, look = window.db, Look(8)
    threads = _asked(monkeypatch)
    _twins(db, look, look.who())
    card = _people_page(qapp, window).overview.same
    assert len(threads) == 1
    _scanning(monkeypatch, window)
    for _ in range(3):
        _twins(db, look, look.who())
        _change(qapp, window)
    assert len(threads) == 1 and card.counter.text() == "1 of 1"
    monkeypatch.undo()
    threads = _asked(monkeypatch)
    _change(qapp, window)  # the scan ended
    assert len(threads) == 1 and card.counter.text() == "1 of 4"


def test_an_answer_while_the_list_is_worked_out_does_not_come_back(qapp, window, monkeypatch):
    db, look = window.db, Look(9)
    _twins(db, look, look.who(), sizes=(5, 4))
    second = _twins(db, look, look.who(), sizes=(3, 3))
    card = _people_page(qapp, window).overview.same
    go, real = threading.Event(), clustering.merge_suggestions

    def slow(conn, *args):
        found = real(conn, *args)  # read before the answer below
        assert go.wait(10)
        return found

    monkeypatch.setattr(clustering, "merge_suggestions", slow)
    window.data_changed()
    _scanning(monkeypatch, window)  # so that the answer itself asks for nothing new
    _click(card.no_btn)
    go.set()
    _settle(qapp)
    assert {card.pair.a, card.pair.b} == set(second) and card.counter.text() == "2 of 2"


def test_only_one_red_button_while_people_are_selected(qapp, window):
    db, look = window.db, Look(10)
    a, b = _twins(db, look, look.who())
    page = _people_page(qapp, window).overview
    page.grid.select_all()
    assert _primaries(page) == ["Merge"] and page.same.isVisible()
    page.grid.clear_selection()
    assert _primaries(page) == ["Yes, merge"]


def test_a_side_opens_its_person_by_mouse_and_keyboard(qapp, window):
    db, look = window.db, Look(11)
    a, b = _twins(db, look, look.who(), sizes=(5, 3))
    people = _people_page(qapp, window)
    card = people.overview.same
    assert all(s.focusPolicy() & Qt.TabFocus for s in card.sides)
    QTest.mouseClick(card.sides[1], Qt.LeftButton)
    assert people.currentWidget() is people.detail and people.detail.person_id == b
    people.back()
    QTest.keyClick(card.sides[0], Qt.Key_Return)
    assert people.currentWidget() is people.detail and people.detail.person_id == a


def test_card_fits_a_small_window_with_long_names(qapp, window):
    db, look = window.db, Look(12)
    _twins(db, look, look.who(), sizes=(8, 6), names=("Anna " * 30, "Bartholomew " * 20))
    window.resize(980, 640)
    card = _people_page(qapp, window).overview.same
    assert card.minimumSizeHint().width() <= 980 - 232
    assert window.width() == 980


def test_no_card_without_suggestions(qapp, window):
    db, look = window.db, Look(13)
    group(db, look.faces(look.who(), 3))
    group(db, look.faces(look.who(), 3))
    assert not _people_page(qapp, window).overview.same.isVisible()


# ---- the Faces tab -------------------------------------------------------------------------------------------------
def _mixed(db, look, videos=True):
    """A person with two faces that are someone else's: (person, own faces, wrong faces, faces in videos)."""
    me, other = look.who(), look.who()
    pid, own = group(db, look.faces(me, 8), "Anna")
    wrong = [add(db, v, pid) for v in look.faces(other, 2)]
    moving = [add(db, v, pid, when=(1000, 2000)) for v in (look.faces(me, 1) + look.faces(other, 1))] if videos else []
    return pid, own, wrong, moving


def _faces_tab(qapp, window, pid):
    _people_page(qapp, window)
    window.open_person(pid)
    page = window.people.detail
    page.tabs.buttons[page.TAB_FACES].click()
    _settle(qapp)
    return page


def _order(qapp, page, i):
    page.face_order.buttons[i].click()
    _settle(qapp)


def _keys(page):
    return [t.key for t in page.faces.flat]


def test_least_alike_first_with_percent_and_videos_apart(qapp, window, monkeypatch):
    db, look = window.db, Look(20)
    pid, own, wrong, moving = _mixed(db, look)
    threads, real = [], clustering.likeness
    monkeypatch.setattr(clustering, "likeness",
                        lambda d, p: threads.append(threading.current_thread()) or real(d, p))
    page = _faces_tab(qapp, window, pid)
    assert page.face_tools.isVisible() and not threads  # newest first: nothing to work out
    newest = _keys(page)
    assert newest == [f.id for f, _ in db.faces_of_person(pid)] and not page.faces.flat[0].badge

    _order(qapp, page, 1)
    assert threads and all(t is not threading.main_thread() for t in threads)
    assert [s.title for s in page.faces.sections] == ["Photos", "Videos"]
    photos, videos = page.faces.sections
    assert {t.key for t in photos.tiles[:2]} == set(wrong) and {t.key for t in photos.tiles} == set(own + wrong)
    assert [t.key for t in videos.tiles] == [moving[1], moving[0]]  # the stranger in the video first
    scores = real(db, pid)
    assert [t.key for t in photos.tiles] == sorted(own + wrong, key=scores.get)
    assert photos.tiles[-1].badge == f"{round(scores[photos.tiles[-1].key] * 100)}%"
    assert all(t.badge.endswith("%") and not t.badge.startswith("-") for t in page.faces.flat)
    assert not page.comparing.text() and "look least like Anna" in page.tab_hint.text()

    _order(qapp, page, 0)
    assert _keys(page) == newest and not page.faces.flat[0].badge and len(page.faces.sections) == 1


def test_the_order_stays_after_an_action(qapp, window, monkeypatch):
    db, look = window.db, Look(21)
    pid, own, wrong, _ = _mixed(db, look, videos=False)
    page = _faces_tab(qapp, window, pid)
    _order(qapp, page, 1)
    before = _keys(page)
    calls, real = [], clustering.likeness
    monkeypatch.setattr(clustering, "likeness", lambda d, p: calls.append(p) or real(d, p))
    page.faces.selected = {before[0]}
    page._faces_sel()
    _click(page.not_btn)
    _settle(qapp)
    assert page.face_order.current() == 1 and _keys(page) == before[1:] and not calls
    assert not page.faces.selected
    window.undo()  # the face goes back to its place
    _settle(qapp)
    assert _keys(page) == before and not calls

    new = add(db, look.faces(look.who(), 1)[0], pid)  # a new face: it needs a likeness
    _change(qapp, window)
    assert calls == [pid] and _keys(page)[0] == new


def test_selection_stays_and_opening_again_works_it_out_afresh(qapp, window, monkeypatch):
    db, look = window.db, Look(22)
    pid, own, wrong, _ = _mixed(db, look, videos=False)
    other = group(db, look.faces(look.who(), 3), "Bob")[0]
    page = _faces_tab(qapp, window, pid)
    page.faces.selected = {own[0]}
    _order(qapp, page, 1)
    assert page.faces.selected == {own[0]}
    calls, real = [], clustering.likeness
    monkeypatch.setattr(clustering, "likeness", lambda d, p: calls.append(p) or real(d, p))
    window.open_person(other)
    page.tabs.buttons[page.TAB_FACES].click()
    _settle(qapp)
    assert page.face_order.current() == 1 and calls == [other] and not page.faces.selected
    window.people.open_person(pid, page.TAB_FACES)
    _settle(qapp)
    assert calls == [other, pid] and set(_keys(page)[:2]) == set(wrong)


def test_a_comparison_that_fails_says_so_and_can_be_tried_again(qapp, window, monkeypatch):
    db, look = window.db, Look(23)
    pid, own, wrong, _ = _mixed(db, look, videos=False)
    page = _faces_tab(qapp, window, pid)
    real = clustering.likeness

    def broken(d, p):
        raise OSError("busy")

    monkeypatch.setattr(clustering, "likeness", broken)
    newest = _keys(page)
    _order(qapp, page, 1)
    assert page.comparing.text().startswith("Couldn't compare") and _keys(page) == newest
    monkeypatch.setattr(clustering, "likeness", real)
    _order(qapp, page, 1)  # the same choice again
    assert not page.comparing.text() and set(_keys(page)[:2]) == set(wrong)


def test_faces_tools_only_on_the_faces_tab(qapp, window):
    db, look = window.db, Look(24)
    pid = group(db, look.faces(look.who(), 4))[0]
    page = _faces_tab(qapp, window, pid)
    assert page.face_tools.isVisible() and page.split_btn.isEnabled() and page.split_action.isEnabled()
    page.tabs.buttons[page.TAB_PHOTOS].click()
    assert not page.face_tools.isVisible()


# ---- split ---------------------------------------------------------------------------------------------------------
def _two_in_one(db, look, sizes=(12, 7), name="Anna", stray=1):
    """One person that is really two, and a face like neither: (person, first faces, second faces, strays)."""
    pid, first = group(db, look.faces(look.who(), sizes[0]), name)
    second_who = look.who()
    second = [add(db, v, pid) for v in look.faces(second_who, sizes[1])]
    strays = [add(db, look.faces(look.who(), 1)[0], pid) for _ in range(stray)]
    return pid, first, second, strays


def _split(qapp, window, pid, button=True):
    page = _faces_tab(qapp, window, pid)
    if button:
        _click(page.split_btn)
    else:
        page.split_action.trigger()
    _settle(qapp)
    return window.people.split


def _groups(split):
    return [set(c.face_ids) for c in split.cards]


def test_split_shows_a_card_for_each_look_and_the_not_sure_ones(qapp, window, monkeypatch):
    db, look = window.db, Look(30)
    pid, first, second, strays = _two_in_one(db, look)
    threads, real = [], clustering.split_person_clusters
    monkeypatch.setattr(clustering, "split_person_clusters",
                        lambda *a: threads.append(threading.current_thread()) or real(*a))
    split = _split(qapp, window, pid, button=False)
    assert window.people.currentWidget() is split
    assert threads and all(t is not threading.main_thread() for t in threads)
    assert _groups(split) == [set(first), set(second), set(strays)]
    assert split.title.text() == "Split Anna" and split.cards[2].accessibleName() == "Not sure, 1 face"
    assert split.cards[2].new_btn is None and split.cards[2].to_btn is None  # they stay
    assert not split.message.isVisible() and not _primaries(split)
    assert split.level.text().startswith("Level ") and split.back_btn.accessibleName() == "Back"
    assert all(c.new_btn.accessibleName() and c.to_btn.isEnabled() for c in split.cards[:2])


def test_move_to_a_new_person_is_one_step_and_works_the_rest_out_again(qapp, window, monkeypatch):
    db, look = window.db, Look(31)
    pid, first, second, _ = _two_in_one(db, look)
    split = _split(qapp, window, pid)
    typed = [None]
    monkeypatch.setattr(dialogs, "ask_text", lambda *a, **k: typed[0])
    _click(split.cards[1].new_btn)
    assert not _steps(db)  # cancelled
    typed[0] = "Bea"
    _click(split.cards[1].new_btn)
    _settle(qapp)
    bea = person_of(db, second[0])
    assert bea != pid and db.person(bea).name == "Bea" and db.person(bea).face_count == 7
    assert db.not_same_people() == {tuple(sorted((pid, bea)))}
    assert _steps(db) == ["Move 7 faces to Bea"]
    assert window.people.currentWidget() is split
    assert set().union(*_groups(split)) == {r[0] for r in db.q("SELECT id FROM faces WHERE person_id=?", (pid,))}
    assert split.message.text().startswith("RulZ found no two groups")

    window.undo()
    _settle(qapp)
    assert {person_of(db, f) for f in first + second} == {pid} and not pairs(db)
    assert _groups(split)[:2] == [set(first), set(second)]


def test_an_empty_name_makes_an_unnamed_person(qapp, window, monkeypatch):
    db, look = window.db, Look(32)
    pid, first, second, _ = _two_in_one(db, look)
    split = _split(qapp, window, pid)
    monkeypatch.setattr(dialogs, "ask_text", lambda *a, **k: "")
    _click(split.cards[0].new_btn)
    _settle(qapp)
    new = person_of(db, first[0])
    assert new != pid and db.person(new).name is None and person_of(db, second[0]) == pid
    assert _steps(db) == ["Move 12 faces to a new person"]


def test_a_name_that_is_taken_asks_to_move_there(qapp, window, monkeypatch):
    db, look = window.db, Look(33)
    pid, first, second, _ = _two_in_one(db, look)
    bob = group(db, look.faces(look.who(), 2), "Bob")[0]
    split = _split(qapp, window, pid)
    typed, answer, told = ["anna"], [False], []
    monkeypatch.setattr(dialogs, "ask_text", lambda *a, **k: typed[0])
    monkeypatch.setattr(dialogs, "info", lambda parent, title, text: told.append(text))
    monkeypatch.setattr(dialogs, "confirm", lambda *a, **k: answer[0])
    _click(split.cards[1].new_btn)  # her own name
    assert told and not _steps(db)
    typed[0] = "Bob"
    _click(split.cards[1].new_btn)
    assert not _steps(db)
    answer[0] = True
    _click(split.cards[1].new_btn)
    _settle(qapp)
    assert person_of(db, second[0]) == bob and db.person(bob).face_count == 9


def test_move_to_another_person(qapp, window, monkeypatch):
    db, look = window.db, Look(34)
    pid, first, second, _ = _two_in_one(db, look)
    bob = group(db, look.faces(look.who(), 2), "Bob")[0]
    split = _split(qapp, window, pid)
    picked, asked = [None], []
    monkeypatch.setattr(dialogs, "pick_person", lambda parent, d, **kw: asked.append(kw["exclude"]) or picked[0])
    _click(split.cards[1].to_btn)
    assert asked == [{pid}] and not _steps(db)
    picked[0] = bob
    _click(split.cards[1].to_btn)
    _settle(qapp)
    assert {person_of(db, f) for f in second} == {bob} and _steps(db) == ["Move 7 faces to Bob"]
    assert db.not_same_people() == {tuple(sorted((pid, bob)))}


def test_faces_that_changed_under_the_question_say_so(qapp, window, monkeypatch):
    db, look = window.db, Look(42)
    pid, first, second, strays = _two_in_one(db, look)
    bob = group(db, look.faces(look.who(), 2), "Bob")[0]
    split = _split(qapp, window, pid)
    told = []
    monkeypatch.setattr(dialogs, "info", lambda parent, title, text: told.append(title))

    def pick(parent, d, **kw):
        db.assign_faces(first + strays, bob)  # e.g. a scan: only the faces to be moved are left
        return bob

    monkeypatch.setattr(dialogs, "pick_person", pick)
    _click(split.cards[1].to_btn)
    _settle(qapp)
    assert told == ["Couldn't move the faces"] and {person_of(db, f) for f in second} == {pid}
    assert window.people.currentWidget() is split and len(split.cards) == 1


def _picks_a_new_name(db, first_change):
    """The picker with a new name typed: ``first_change()`` happens while it is open."""
    def pick(parent, d, **kw):
        first_change()
        return db.create_person("Cleo")
    return pick


def test_a_move_to_a_new_name_that_fails_leaves_nobody_behind(qapp, window, monkeypatch):
    db, look = window.db, Look(43)
    pid, first, second, strays = _two_in_one(db, look)
    split = _split(qapp, window, pid)
    told, toasts = [], []
    monkeypatch.setattr(dialogs, "info", lambda parent, title, text: told.append(title))
    monkeypatch.setattr(db, "on_step_recorded", lambda step_id, label: toasts.append(label))
    monkeypatch.setattr(dialogs, "pick_person", _picks_a_new_name(db, lambda: db.unassign_faces(second)))
    _click(split.cards[1].to_btn)
    _settle(qapp)
    assert told == ["Couldn't move the faces"]
    assert db.person_by_name("Cleo") is None and _ids(db) == {pid}
    assert not _steps(db) and not toasts and len(split.cards) == 2  # worked out again, without those taken


def test_a_move_to_a_new_name_from_a_person_who_is_gone_leaves_nobody_behind(qapp, window, monkeypatch):
    db, look = window.db, Look(44)
    pid, first, second, _ = _two_in_one(db, look)
    split = _split(qapp, window, pid)
    monkeypatch.setattr(dialogs, "pick_person", _picks_a_new_name(db, lambda: db.ungroup_person(pid)))
    with pytest.raises(PersonGone):  # the window says so
        split._move_to(second)
    assert db.person_by_name("Cleo") is None and not _steps(db)


def _counted_splits(monkeypatch):
    calls, real = [], clustering.split_person_clusters

    def counted(*args):
        calls.append(args[1])
        return real(*args)

    monkeypatch.setattr(clustering, "split_person_clusters", counted)
    return calls


def test_faces_a_scan_adds_do_not_throw_the_groups_away(qapp, window, monkeypatch):
    db, look = window.db, Look(45)
    pid, first, second, _ = _two_in_one(db, look, sizes=(60, 30))
    window.resize(980, 640)
    _scanning(monkeypatch, window)
    split = _split(qapp, window, pid)  # opened during the scan: worked out all the same
    calls = _counted_splits(monkeypatch)
    split.cards[0].strip.more.click()
    _settle(qapp)
    bar = split.area.verticalScrollBar()
    bar.setValue(bar.maximum() // 2)
    cards, at = list(split.cards), bar.value()
    assert cards and at and not split.changed.isVisible()

    new = add(db, look.faces(look.who(), 1)[0], pid)
    _change(qapp, window)
    assert split.cards == cards and cards[0].strip.open and bar.value() == at and not calls
    assert split.changed.isVisible() and cards[1].to_btn.isEnabled()
    _click(split.changed_btn)
    _settle(qapp)
    assert calls == [pid] and not split.changed.isVisible()
    assert new in set().union(*_groups(split))

    add(db, look.faces(look.who(), 1)[0], pid)
    _change(qapp, window)
    assert split.changed.isVisible() and len(calls) == 1
    monkeypatch.setattr(type(window.scanner), "running", property(lambda self: False))
    _change(qapp, window)  # the scan ended
    assert len(calls) == 2 and not split.changed.isVisible()


def test_faces_that_went_or_came_back_by_undo_are_worked_out_during_a_scan(qapp, window, monkeypatch):
    db, look = window.db, Look(46)
    pid, first, second, _ = _two_in_one(db, look)
    bob = group(db, look.faces(look.who(), 2), "Bob")[0]
    split = _split(qapp, window, pid)
    _scanning(monkeypatch, window)
    calls = _counted_splits(monkeypatch)
    monkeypatch.setattr(dialogs, "pick_person", lambda parent, d, **kw: bob)
    _click(split.cards[1].to_btn)  # faces went
    _settle(qapp)
    assert len(calls) == 1 and second[0] not in set().union(*_groups(split))
    window.undo()  # faces came, but the user's own doing
    _settle(qapp)
    assert len(calls) == 2 and set(second) in _groups(split) and not split.changed.isVisible()


def test_faces_added_while_the_groups_are_worked_out_do_not_start_it_over(qapp, window, monkeypatch):
    db, look = window.db, Look(47)
    pid, *_ = _two_in_one(db, look)
    _scanning(monkeypatch, window)
    go, calls, real = threading.Event(), [], clustering.split_person_clusters

    def slow(*args):
        calls.append(args[1])
        assert go.wait(10)
        return real(*args)

    monkeypatch.setattr(clustering, "split_person_clusters", slow)
    page = _people_page(qapp, window)
    page.open_split(pid)
    split = page.split
    for _ in range(3):
        add(db, look.faces(look.who(), 1)[0], pid)
        window.data_changed()
    go.set()
    _settle(qapp)
    assert len(calls) == 1 and split.cards and split.changed.isVisible()


def test_one_look_says_so_and_its_group_cannot_take_everyone(qapp, window):
    db, look = window.db, Look(35)
    pid = group(db, [look.first] * 6)[0]
    split = _split(qapp, window, pid)
    assert split.title.text() == "Split this person" and len(split.cards) == 1
    assert split.message.isVisible()
    assert split.message.text() == "RulZ found no two groups of faces that look different."
    card = split.cards[0]
    assert not card.new_btn.isEnabled() and not card.to_btn.isEnabled()
    assert not split.coarser_btn.isEnabled() and not split.finer_btn.isEnabled()


def test_coarser_and_finer(qapp, window, monkeypatch):
    db, look = window.db, Look(36)
    pid = group(db, look.faces(look.who(), 30, near=0.66))[0]
    split = _split(qapp, window, pid)
    steps = clustering.split_person_clusters(db, pid).steps
    assert steps > 2
    asked, real = [], clustering.split_person_clusters
    monkeypatch.setattr(clustering, "split_person_clusters",
                        lambda d, p, step=None: asked.append(step) or real(d, p, step))
    while split.coarser_btn.isEnabled():
        split.coarser_btn.click()
        _settle(qapp)
    assert split.level.text() == f"Level 1 of {steps}"
    split.finer_btn.click()
    split.finer_btn.click()  # before the first answer is in: the last one counts
    _settle(qapp)
    assert split.level.text() == f"Level 3 of {steps}" and sorted(asked[-2:]) == [1, 2]  # two threads, any order
    assert _groups(split)[:len(real(db, pid, 2).clusters)] == [set(c) for c in real(db, pid, 2).clusters]


def test_back_returns_to_the_person_and_a_gone_person_to_the_overview(qapp, window):
    db, look = window.db, Look(37)
    pid, *_ = _two_in_one(db, look)
    split = _split(qapp, window, pid)
    _click(split.back_btn)
    assert window.people.currentWidget() is window.people.detail and window.people.detail.person_id == pid
    _click(window.people.detail.split_btn)
    _settle(qapp)
    window.navigate(window.LIBRARY)
    db.ungroup_person(pid)
    window.data_changed()
    window.navigate(window.PEOPLE)  # the page was left on the split view
    assert window.people.currentWidget() is window.people.overview


def test_clicking_people_again_leaves_the_split_view(qapp, window):
    db, look = window.db, Look(38)
    pid, *_ = _two_in_one(db, look)
    _split(qapp, window, pid)
    window.navigate(window.PEOPLE)
    assert window.people.currentWidget() is window.people.overview


def test_many_faces_show_two_rows_and_all_on_request(qapp, window, monkeypatch):
    db, look = window.db, Look(39)
    pid, first, second, _ = _two_in_one(db, look, sizes=(150, 30))
    window.resize(980, 640)
    split = _split(qapp, window, pid)
    card = split.cards[0]
    strip = card.strip
    shown = len(strip.flat)
    assert 0 < shown < 40 and strip.verticalScrollBar().maximum() == 0  # two rows, nothing to scroll
    assert strip.more.isVisible() and strip.more.text() == "Show all 150"
    assert split.area.verticalScrollBar().maximum() > 0
    over = strip.viewport().mapTo(window, strip.viewport().rect().center())
    QTest.wheelEvent(window.windowHandle(), QPointF(over), QPoint(0, -120))
    qapp.processEvents()
    assert split.area.verticalScrollBar().value() > 0  # the wheel over the two rows scrolls the page
    split.area.verticalScrollBar().setValue(0)
    low = strip.height()
    strip.more.click()
    _settle(qapp)
    assert len(strip.flat) == 150 and strip.height() > low and strip.verticalScrollBar().maximum() > 0
    assert strip.more.text() == "Show fewer"
    strip.more.click()
    _settle(qapp)
    assert len(strip.flat) == shown and strip.height() == low
    assert not split.cards[2].strip.more.isVisible()  # one face: it is all there
    window.resize(1400, 800)
    _settle(qapp)
    assert len(strip.flat) > shown  # a wider window has room for more

    opened = []
    monkeypatch.setattr(window, "open_viewer", lambda ids, i, **kw: opened.append((ids, kw)))
    strip.setFocus(Qt.TabFocusReason)
    QTest.keyClick(strip, Qt.Key_Return)
    face = db.face(strip.flat[0].key)
    assert opened == [([face.photo_id], {"highlight_face": face.id})]


def test_many_groups_come_twenty_at_a_time(qapp, window, monkeypatch):
    db, look = window.db, Look(40)
    pid, ids = group(db, look.faces(look.who(), 50))
    view = clustering.SplitView([ids[i:i + 2] for i in range(0, 50, 2)], [], 0, 1)
    monkeypatch.setattr(clustering, "split_person_clusters", lambda *a: view)
    split = _split(qapp, window, pid)
    assert len(split.cards) == 20 and split.more_btn.isVisible() and split.more_btn.text().endswith("(5 left)")
    _click(split.more_btn)
    assert len(split.cards) == 25 and not split.more_btn.isVisible()


def test_split_that_fails_can_be_tried_again(qapp, window, monkeypatch):
    db, look = window.db, Look(41)
    pid, *_ = _two_in_one(db, look)
    real = clustering.split_person_clusters

    def broken(*args):
        raise OSError("busy")

    monkeypatch.setattr(clustering, "split_person_clusters", broken)
    split = _split(qapp, window, pid)
    assert split.retry_btn.isVisible() and split.message.text().startswith("Couldn't") and not split.cards
    monkeypatch.setattr(clustering, "split_person_clusters", real)
    _click(split.retry_btn)
    _settle(qapp)
    assert len(split.cards) == 3 and not split.retry_btn.isVisible()


# ---- the button to Unsorted faces ------------------------------------------------------------------------------------
def test_unsorted_button_shows_the_count_and_opens_the_page(qapp, window, monkeypatch):
    db, look = window.db, Look(50)
    group(db, look.faces(look.who(), 2))
    page = _people_page(qapp, window).overview
    assert not page.unsorted_btn.isVisible()  # nothing there

    loose = [add(db, v) for v in look.faces(look.who(), 3)]
    _change(qapp, window)
    assert page.unsorted_btn.isVisible() and page.unsorted_btn.text() == "Unsorted faces (3)"
    db.ignore_faces(loose)
    _change(qapp, window)
    assert page.unsorted_btn.isVisible() and page.unsorted_btn.text() == "Unsorted faces"  # "not a face" ones

    opened = []

    class Stub(QWidget):
        def __init__(self, ctx, owner):
            super().__init__()
            self.owner = owner

        def open(self):
            opened.append("open")

        def refresh(self):
            opened.append("refresh")

    stub = types.ModuleType("rulz.ui.unsorted_page")
    stub.UnsortedPage = Stub
    monkeypatch.setitem(sys.modules, "rulz.ui.unsorted_page", stub)
    people = window.people
    _click(page.unsorted_btn)
    assert people.currentWidget() is people.unsorted and people.count() == 4 and opened == ["open"]
    window.data_changed()
    assert opened == ["open", "refresh"]
    people.unsorted.owner.back()
    assert people.currentWidget() is people.overview
    _click(page.unsorted_btn)
    assert people.count() == 4 and opened[-1] == "open"  # made once


def test_faces_in_videos_alone_still_give_the_button(qapp, window):
    db, look = window.db, Look(51)
    add(db, look.first, when=(1000, 2000))
    page = _people_page(qapp, window).overview
    assert page.unsorted_btn.isVisible() and page.unsorted_btn.text() == "Unsorted faces"


def test_the_count_is_read_in_the_background(qapp, window, monkeypatch):
    db, look = window.db, Look(52)
    add(db, look.first)
    real, threads = type(db).unsorted_count, []
    monkeypatch.setattr(type(db), "unsorted_count",
                        lambda self, *a: threads.append(threading.current_thread()) or real(self, *a))
    _people_page(qapp, window)
    assert threads and all(t is not threading.main_thread() for t in threads)


def test_theme_switch_on_the_new_views(qapp, window):
    db, look = window.db, Look(53)
    pid, *_ = _two_in_one(db, look)
    _twins(db, look, look.who())
    people = _people_page(qapp, window)
    window.set_theme(False)
    assert people.overview.same.isVisible()
    split = _split(qapp, window, pid)
    window.set_theme(True)
    _settle(qapp)
    assert len(split.cards) == 3
