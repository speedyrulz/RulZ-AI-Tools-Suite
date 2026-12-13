"""Tags and words panel: counting, finding, renaming, deleting, the grid filter and the panel."""
import random
import time

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QInputDialog, QMessageBox

from captioner import terms
from captioner.model import FilterProxy, ImageModel
from captioner.terms_panel import TermsPanel

T, W = terms.TAGS, terms.WORDS


def _counts(captions, mode=T, hide=False):
    rows, filled = terms.count_terms(captions, mode, hide)
    return dict(rows), filled


# ------------------------------------------------------------------ counting
def test_tags_split_on_commas_newlines_semicolons_and_normalize():
    got, filled = _counts(["Red  Hair, smile;  Smile\nsmile ,", "red hair,,  ", "", "   "])
    assert got == {"red hair": 2, "smile": 1}  # a caption counts a tag once; case and spaces don't matter
    assert filled == 2  # empty captions are not counted


def test_words_count_captions_not_occurrences():
    got, filled = _counts(["Red hair, red dress", "a red car", "Don't stop"], W)
    assert got["red"] == 2 and got["hair"] == 1 and got["don't"] == 1
    assert filled == 3


def test_sorted_by_count_then_name():
    rows, _ = terms.count_terms(["b, a", "b, c", "d"], T)
    assert rows == [("b", 2), ("a", 1), ("c", 1), ("d", 1)]


def test_hide_common_words():
    got, _ = _counts(["a woman with her dog in the park"], W, hide=True)
    assert set(got) == {"woman", "dog", "park"}
    assert "the" in _counts(["the dog"], W)[0]


def test_has_term_both_modes():
    assert terms.has_term("Red Hair, smile", "red  hair", T)
    assert not terms.has_term("red hairband, smile", "red hair", T)  # a tag, not part of one
    assert terms.has_term("a Red hair girl", "red hair", W)
    assert not terms.has_term("a red hairband", "red hair", W)
    assert not terms.has_term("anything", "", T) and not terms.has_term("anything", " ", W)


# ------------------------------------------------------------------ rename and delete
def test_rename_tag_keeps_order_and_separators_and_drops_the_duplicate():
    assert terms.rename_term("blonde, blond, smile", "blond", "blonde") == "blonde, smile"
    assert terms.rename_term("smile, blond, blonde", "blond", "blonde") == "smile, blonde"
    assert terms.rename_term("Smile,  Blond ;x", "blond", " golden ") == "Smile,  golden ;x"
    assert terms.rename_term("a, b", "zzz", "c") == "a, b"


def test_rename_word_whole_words_any_case():
    assert terms.rename_term("A Blond girl, blonde hair, blond", "blond", "golden", W) == \
        "A golden girl, blonde hair, golden"


def test_delete_tag_and_word():
    assert terms.delete_term("a, b, c", "b") == "a, c"
    assert terms.delete_term("a, b, c", "c") == "a, b"
    assert terms.delete_term("a, b, c", "a") == "b, c"
    assert terms.delete_term("a, B, c, b", "b") == "a, c"
    assert terms.delete_term("a, b", "zzz") == "a, b"
    assert terms.delete_term("a girl with red hair, smiling", "with", W) == "a girl red hair, smiling"
    assert terms.delete_term("x, a girl, y", "girl", W) == "x, a, y"


def test_delete_leaving_nothing_is_empty():
    assert terms.delete_term("only", "only") == ""
    assert terms.delete_term("only", "only", W) == ""


def test_plans():
    caps = [(0, "a, b"), (1, "b"), (2, "c")]
    changes, preview, empty = terms.plan_delete(caps, "b")
    assert changes == [(0, "a")] and preview == [(0, "a, b", "a")] and empty == [1]
    changes, preview = terms.plan_rename(caps, "b", "z")
    assert changes == [(0, "a, z"), (1, "z")] and preview[1] == (1, "b", "z")
    assert terms.plan_rename(caps, "q", "z") == ([], [])


# ------------------------------------------------------------------ speed
def test_counting_20000_captions_is_fast():
    rnd = random.Random(1)
    vocab = [f"tag word{i} x" for i in range(5000)]
    caps = [", ".join(rnd.choice(vocab) for _ in range(27)) for _ in range(20000)]  # ~80 words each
    for mode in (T, W):
        start = time.perf_counter()
        terms.count_terms(caps, mode)
        assert time.perf_counter() - start < 3.0


# ------------------------------------------------------------------ the grid filter
def _model(tmp_path, captions):
    paths = []
    for i, caption in enumerate(captions):
        p = tmp_path / f"img{i}.png"
        p.write_bytes(b"")
        (tmp_path / f"img{i}.txt").write_text(caption, encoding="utf-8")
        paths.append(str(p))
    m = ImageModel()
    m.add_paths(paths)
    proxy = FilterProxy()
    proxy.setSourceModel(m)
    return m, proxy


def _names(proxy):
    return sorted(proxy.data(proxy.index(r, 0), Qt.UserRole + 1).replace("\\", "/").rsplit("/", 1)[1]
                  for r in range(proxy.rowCount()))


def test_proxy_term_filter_combines_with_mode_and_search(tmp_path):
    m, proxy = _model(tmp_path, ["red hair, smile", "red hairband, smile", "smile", ""])
    assert proxy.rowCount() == 4
    proxy.set_term("smile", T)
    assert _names(proxy) == ["img0.png", "img1.png", "img2.png"]
    proxy.set_term("red hair", T)
    assert _names(proxy) == ["img0.png"]
    proxy.set_term("red hair", W)
    assert _names(proxy) == ["img0.png"]
    proxy.set_term("smile", T)
    proxy.set_filter(text="hairband")
    assert _names(proxy) == ["img1.png"]
    proxy.set_filter(text="")
    proxy.set_filter(mode="missing")
    assert _names(proxy) == []  # a captioned image can't also be "missing"
    proxy.set_filter(mode="all")
    proxy.set_term("")
    assert proxy.rowCount() == 4


def test_proxy_term_filter_keeps_the_open_editor_row(tmp_path):
    m, proxy = _model(tmp_path, ["a", "b"])
    proxy.set_term("a", T)
    assert proxy.rowCount() == 1
    proxy.held.add(m.items[1]["path"])
    proxy.set_term("a", T)
    assert proxy.rowCount() == 2


# ------------------------------------------------------------------ the panel
class Fake:
    def __init__(self, caps):
        self.caps = list(caps)
        self.calls = []

    def get(self):
        return list(enumerate(self.caps))

    def apply(self, changes, label):
        self.calls.append((list(changes), label))
        for r, text in changes:
            self.caps[r] = text
        return len(changes), [], []


def _panel(caps):
    fake = Fake(caps)
    panel = TermsPanel(fake.get, fake.apply)
    panel.show()
    return fake, panel


def _row(panel, term):
    for r in range(panel.proxy.rowCount()):
        if panel.proxy.index(r, 0).data() == term:
            return r
    raise AssertionError(term)


def _click(panel, term):
    idx = panel.proxy.index(_row(panel, term), 0)
    panel.view.setCurrentIndex(idx)
    panel.view.clicked.emit(idx)


def test_panel_shows_counts():
    fake, panel = _panel(["red hair, smile", "smile", "x, smile"])
    assert panel.total_label.text() == "3 terms in 3 captions"
    assert panel.proxy.index(0, 0).data() == "smile" and panel.proxy.index(0, 1).data() == "3"
    assert panel.proxy.index(0, 2).data() == "100.0%"
    panel.search.setText("red")
    assert panel.proxy.rowCount() == 1
    panel.mode_box.setCurrentIndex(1)
    assert panel.hide_common.isEnabled()
    panel.search.setText("")
    assert panel.proxy.index(0, 0).data() == "smile"


def test_panel_does_no_work_while_hidden():
    fake = Fake(["a"])
    calls = []
    panel = TermsPanel(lambda: calls.append(1) or fake.get(), fake.apply)
    panel.refresh()
    assert not calls
    panel.show()
    assert calls and panel.model.rowCount() == 1


def test_click_emits_filter_and_clear():
    fake, panel = _panel(["a, b", "a"])
    got = []
    panel.filter_requested.connect(lambda t, m: got.append((t, m)))
    _click(panel, "a")
    assert got == [("a", T)] and not panel.filter_row.isHidden()
    assert "a" in panel.filter_label.text()
    panel.clear_btn.click()
    assert got[-1] == ("", T) and panel.filter_row.isHidden()
    _click(panel, "b")
    panel.mode_box.setCurrentIndex(1)  # a filter in one mode is dropped when the mode changes
    assert got[-1][0] == ""
    assert panel.active == ""


def test_rename_through_apply(monkeypatch):
    fake, panel = _panel(["blond, smile", "blond", "x"])
    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *a, **k: ("golden", True)))
    seen = []
    monkeypatch.setattr(panel, "_confirm", lambda title, summary, preview: seen.append((summary, preview)) or True)
    _click(panel, "blond")
    got = []
    panel.filter_requested.connect(lambda t, m: got.append(t))
    panel.rename_btn.click()
    assert fake.calls == [([(0, "golden, smile"), (1, "golden")], "rename tag")]
    assert "2 caption" in seen[0][0] and len(seen[0][1]) == 2
    assert fake.caps == ["golden, smile", "golden", "x"]
    assert panel.active == "golden" and got[-1] == "golden"
    assert dict((panel.proxy.index(r, 0).data(), panel.proxy.index(r, 1).data())
                for r in range(panel.proxy.rowCount()))["golden"] == "2"


def test_rename_cancelled_changes_nothing(monkeypatch):
    fake, panel = _panel(["blond"])
    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *a, **k: ("golden", True)))
    monkeypatch.setattr(panel, "_confirm", lambda *a: False)
    _click(panel, "blond")
    panel.rename_btn.click()
    assert not fake.calls


def test_delete_through_apply_skips_empty(monkeypatch):
    fake, panel = _panel(["a, b", "b", "c, b"])
    shown = []
    monkeypatch.setattr(panel, "_confirm", lambda title, summary, preview: shown.append(summary) or True)
    _click(panel, "b")
    panel.delete_btn.click()
    assert fake.calls == [([(0, "a"), (2, "c")], "delete tag")]
    assert "left empty" in shown[0]
    assert fake.caps == ["a", "b", "c"]  # the caption that would be empty is untouched


def test_delete_word_label(monkeypatch):
    fake, panel = _panel(["a red hat", "blue"])
    panel.mode_box.setCurrentIndex(1)
    monkeypatch.setattr(panel, "_confirm", lambda *a: True)
    _click(panel, "red")
    panel.delete_btn.click()
    assert fake.calls == [([(0, "a hat")], "delete word")]


def test_buttons_need_a_selection():
    fake, panel = _panel(["a"])
    assert not panel.rename_btn.isEnabled()
    _click(panel, "a")
    assert panel.rename_btn.isEnabled() and panel.delete_btn.isEnabled()


# ------------------------------------------------------------------ review fixes
def test_word_matching_uses_the_counting_boundaries():
    assert not terms.has_term("I can't go", "can", W)
    assert terms.has_term("I can go", "can", W)
    assert terms.rename_term("can't, can", "can", "could", W) == "can't, could"
    assert terms.delete_term("it can't, can", "can", W) == "it can't"
    assert terms.has_term("o'clock", "o'clock", W) and not terms.has_term("o'clock", "clock", W)


def test_sentence_end_punctuation_is_not_part_of_a_tag():
    got, _ = _counts(["head and shoulders.", "head and shoulders, x!", "indoor lighting ."])
    assert got == {"head and shoulders": 2, "x": 1, "indoor lighting": 1}
    assert terms.has_term("a, head and shoulders.", "head and shoulders", T)
    assert terms.rename_term("a, blond.", "blond", "blonde") == "a, blonde."
    assert terms.rename_term("a, blond.", "blond", "blonde.") == "a, blonde."
    assert terms.delete_term("a, blond.", "blond") == "a"
    assert terms.delete_term("blond., a", "blond") == "a"


def test_stale_plan_is_not_written_over_a_new_caption(monkeypatch):
    fake, panel = _panel(["red, cat", "red"])
    monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *a, **k: ("blue", True)))

    def confirm(title, summary, preview):
        fake.caps[0] = "red, dog"  # a job saved a caption while the dialog was open
        return True
    monkeypatch.setattr(panel, "_confirm", confirm)
    warned = []
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda p, t, m, *a: warned.append(m)))
    _click(panel, "red")
    panel.rename_btn.click()
    assert fake.calls == [([(1, "blue")], "rename tag")]
    assert fake.caps == ["red, dog", "blue"]
    assert warned and "changed while" in warned[0]
