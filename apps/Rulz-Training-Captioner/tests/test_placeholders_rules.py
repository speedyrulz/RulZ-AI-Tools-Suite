"""Prompt placeholders, re-caption flagged, and the required and banned words."""
import threading

import pytest
from PySide6.QtCore import QItemSelectionModel, Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication

from captioner import backend, check, edits, main_window, placeholders, rules_dialog
from captioner.config import DEFAULT_SETTINGS
from captioner.model import ImageModel
from captioner.prompt_dialogs import RecaptionDialog


def _image(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = QImage(16, 16, QImage.Format_RGB32)
    img.fill(QColor("green"))
    assert img.save(str(path))
    return str(path)


# ------------------------------------------------------------------ placeholders
def test_fill_replaces_the_three_placeholders():
    p = "C:/data/red_dress/Photo_001__a.png"
    assert placeholders.fill("{folder} / {filename} / {trigger}", p, "ohwx") == "red dress / Photo 001 a / ohwx"
    assert placeholders.fill("a {trigger} in {folder}, {folder}", p, "") == "a  in red dress, red dress"


def test_fill_leaves_everything_else_as_written():
    p = "C:/data/red_dress/a.png"
    text = 'Reply as {"caption": "..."} not {Folder} or {FILENAME} or { folder } or {{trigger}} or {0}'
    assert placeholders.fill(text, p, "ohwx") == (
        'Reply as {"caption": "..."} not {Folder} or {FILENAME} or { folder } or {ohwx} or {0}')
    assert placeholders.fill("", p, "x") == "" and placeholders.fill(None, p, "x") is None


def test_fill_is_one_pass_and_empty_values_give_nothing():
    # a folder named like a placeholder is not replaced again
    assert placeholders.fill("{folder}|{trigger}", "C:/x/{trigger}/a.png", "ohwx") == "{trigger}|ohwx"
    assert placeholders.fill("[{folder}]", "a.png", "") == "[]"  # no folder
    assert placeholders.fill("{filename}", "C:/x/a__b  c.png") == "a b c"


def test_has_placeholder():
    assert placeholders.has_placeholder("a {trigger}") and not placeholders.has_placeholder("a {other} {Trigger}")
    assert not placeholders.has_placeholder("") and not placeholders.has_placeholder(None)


# ------------------------------------------------------------------ the local engine
def _run_local(monkeypatch, s, system, user, paths):
    sent, got = [], {"captioned": [], "failed": []}
    monkeypatch.setattr(backend, "encode_image", lambda path, side: "b64")

    def fake_request(ep, b64, sys_p, user_p, s_p, session, wait=None):
        sent.append((sys_p, user_p))
        return ("" if "empty" in user_p else "A cat."), "stop"
    monkeypatch.setattr(backend, "request_with_retry", fake_request)
    eng = backend.CaptionEngine()
    done = threading.Event()
    eng.captioned.connect(lambda p, t: got["captioned"].append((p, t)), Qt.DirectConnection)
    eng.failed.connect(lambda p, e: got["failed"].append((p, e)), Qt.DirectConnection)
    eng.finished.connect(done.set, Qt.DirectConnection)
    eng.start(paths, [{"url": "http://x/v1", "model": "default", "slots": 1, "name": "x"}], system, user, s)
    assert done.wait(10)
    for t in eng._threads:
        t.join(5)
    return sent, got


def test_engine_fills_prompts_prefix_and_suffix_for_each_image(monkeypatch):
    s = dict(DEFAULT_SETTINGS, trigger="ohwx", prefix="{trigger}, {folder}, ", suffix=", {filename}",
             max_image_side=64)
    paths = ["C:/d/red_dress/a_1.png", "C:/d/blue_coat/b.png"]
    sent, got = _run_local(monkeypatch, s, "System {trigger} {folder}", "User {filename}", paths)
    assert sorted(sent) == [("System ohwx blue coat", "User b"), ("System ohwx red dress", "User a 1")]
    assert sorted(got["captioned"]) == [("C:/d/blue_coat/b.png", "ohwx, blue coat, A cat., b"),
                                        ("C:/d/red_dress/a_1.png", "ohwx, red dress, A cat., a 1")]
    assert s["prefix"] == "{trigger}, {folder}, "  # the templates themselves are untouched


def test_engine_empty_reply_is_still_a_failure_with_a_filled_prefix(monkeypatch):
    s = dict(DEFAULT_SETTINGS, trigger="ohwx", prefix="{trigger}, ", max_image_side=64)
    sent, got = _run_local(monkeypatch, s, "", "empty {folder}", ["C:/d/x/a.png"])
    assert got["captioned"] == [] and len(got["failed"]) == 1 and "empty caption" in got["failed"][0][1]


def test_engine_without_a_trigger_setting_still_runs(monkeypatch):
    s = {k: v for k, v in DEFAULT_SETTINGS.items() if k != "trigger"}
    sent, got = _run_local(monkeypatch, dict(s, max_image_side=64, prefix="{trigger}>"), "", "u", ["C:/d/x/a.png"])
    assert got["captioned"] == [("C:/d/x/a.png", ">A cat.")]


# ------------------------------------------------------------------ the check
def codes(text, **kw):
    return [c for c, _ in check.inspect(text, **kw)[0]]


def test_required_words_flag_a_caption_that_lacks_one():
    issues = check.inspect("a woman in a red dress", required=["ohwx"])[0]
    assert issues == [("required", 'missing "ohwx"')]
    assert codes("OHWX, a woman", required=["ohwx"]) == []  # any case, and the prefix counts
    assert codes("ohwxs a woman", required=["ohwx"]) == ["required"]  # whole words only
    assert check.inspect("a woman", required=["ohwx", "red dress"])[0] == [("required", 'missing "ohwx", "red dress"')]
    assert codes("a woman in a red dress", required=["red dress", "  "]) == []
    assert check.inspect("   ", required=["ohwx"]) == ([], 0, "")  # an empty caption is not flagged for it
    assert check.TAGS["required"] == "missing word" and check.TAGS["banned"] == "banned word"


def test_banned_words_flag_a_caption_that_has_one():
    find = check.word_finder(["blonde hair", "watermark"])
    assert check.inspect("a woman with Blonde Hair", find_banned=find)[0] == [("banned", 'contains "Blonde Hair"')]
    assert codes("a woman, blonde hairs", find_banned=find) == []
    assert codes("", find_banned=find) == []
    assert ("required", "Missing a required word") in check.CHECKS and ("banned", "Contains a banned word") in check.CHECKS


def test_the_new_checks_can_be_switched_off():
    infos = [check.inspect("a woman, blonde hair", required=["ohwx"], find_banned=check.word_finder(["blonde hair"]))]
    assert [c for c, _ in check.review(infos)[0]] == ["required", "banned"]
    assert check.review(infos, skip={"required"})[0][0][0] == "banned"
    assert check.review(infos, skip={"required", "banned"}) == [()]


# ------------------------------------------------------------------ the model's check with placeholders
def _model(tmp_path, items):
    """items: [(folder, name, caption)]"""
    paths = []
    for folder, name, caption in items:
        p = _image(tmp_path / folder / f"{name}.png")
        (tmp_path / folder / f"{name}.txt").write_text(caption, encoding="utf-8")
        paths.append(p)
    m = ImageModel()
    m.add_paths(paths)
    return m


def _codes(m, row):
    return [c for c, _ in m.items[row].get("issues", ())]


def _by_name(m, fn):
    """{image name: fn(row)}: the grid lists the images folder by folder, so rows are looked up by name."""
    return {m.items[r]["path"].replace("\\", "/").rsplit("/", 1)[1][:-4]: fn(r) for r in range(len(m.items))}


def test_required_words_with_trigger_and_folder_placeholders(tmp_path):
    m = _model(tmp_path, [("red_dress", "a", "ohwx, a woman"), ("red_dress", "b", "a woman"),
                          ("blue_coat", "c", "blue coat, a man"), ("blue_coat", "d", "a man in a coat")])
    m.set_review_options(trigger="ohwx", required=["{trigger}"], banned=["watermark"])
    m.recheck()
    codes_ = lambda: _by_name(m, lambda r: _codes(m, r))  # noqa: E731
    assert codes_() == {"a": [], "b": ["required"], "c": ["required"], "d": ["required"]}
    assert 'missing "ohwx"' in _by_name(m, lambda r: m.data(m.index(r), Qt.ToolTipRole))["b"]
    m.set_review_options(trigger="ohwx", required=["{folder}"])
    m.recheck()
    assert codes_() == {"a": ["required"], "b": ["required"], "c": [], "d": ["required"]}
    assert _by_name(m, lambda r: m.data(m.index(r), Qt.ToolTipRole))["a"].endswith('missing "red dress"')
    m.set_review_options(trigger="", required=["{trigger}"])  # an empty trigger asks for nothing
    m.recheck()
    assert codes_() == {"a": [], "b": [], "c": [], "d": []}


def test_banned_words_flag_in_the_model(tmp_path):
    m = _model(tmp_path, [("a", "1", "a woman, blonde hair, smiling"), ("a", "2", "a woman, smiling")])
    m.set_review_options(banned=["blonde hair"])
    m.recheck()
    assert [_codes(m, r) for r in range(2)] == [["banned"], []] and m.review == 1
    m.set_review_options(banned=["blonde hair"], skip=["banned"])
    m.recheck()
    assert m.review == 0


def test_the_prefix_is_filled_per_image_when_the_check_looks_at_how_a_caption_starts(tmp_path):
    m = _model(tmp_path, [("x", "alpha", "alpha, I'm sorry, I can't help with that."),
                          ("x", "beta", "alpha, I'm sorry, I can't help with that!")])
    m.set_review_options(prefix="{filename}, ")
    m.recheck()
    # image 0's prefix is "alpha, ": what follows is a refusal; image 1's is "beta, ": "alpha, I'm sorry" is not
    assert _by_name(m, lambda r: _codes(m, r)) == {"alpha": ["refusal"], "beta": []}


# ------------------------------------------------------------------ removing banned words
@pytest.mark.parametrize("caption,words,want", [
    ("a woman, blonde hair, smiling", ["blonde hair"], "a woman, smiling"),
    ("A woman with blonde hair smiling.", ["blonde hair"], "A woman with smiling."),
    ("Blonde hair, red dress", ["blonde hair"], "red dress"),
    ("a woman, smiling, BLONDE HAIR", ["blonde hair"], "a woman, smiling"),
    ("a woman, blonde hair.", ["blonde hair"], "a woman."),
    ("a woman , blonde hair , smiling", ["blonde hair"], "a woman, smiling"),
    ("blonde hair, blonde hair, a woman", ["blonde hair"], "a woman"),
    ("a woman, blonde hairs, smiling", ["blonde hair"], "a woman, blonde hairs, smiling"),  # whole words only
    ("a woman, red hair, red coat", ["red", "red hair"], "a woman, coat"),  # the longer one first
    ("a woman with blonde hair and a watermark", ["blonde hair", "watermark"], "a woman with and a"),
])
def test_remove_words(caption, words, want):
    new, n = edits.remove_words(caption, words)
    assert new == want
    assert (n > 0) == (new != caption)


def test_remove_words_changes_nothing_without_a_match_or_words():
    assert edits.remove_words("a  woman ,, smiling", ["blonde hair"]) == ("a  woman ,, smiling", 0)  # not tidied
    assert edits.remove_words("a woman", []) == ("a woman", 0)
    assert edits.remove_words("a woman", ["", "  "]) == ("a woman", 0)


def test_a_caption_that_would_be_empty_is_skipped_and_counted():
    captions = [(0, "blonde hair"), (1, "Blonde hair, blonde hair."), (2, "a woman, blonde hair"), (3, "a cat")]
    changes, preview, removed, empty = edits.plan_removal(captions, ["blonde hair"])
    assert changes == [(2, "a woman")] and removed == 1 and empty == [0, 1]
    assert preview == [(2, "a woman, blonde hair", "a woman")]


def test_remove_banned_dialog_previews_then_applies_one_step():
    captions = [(i, f"a woman {i}, blonde hair, smiling") for i in range(60)] + [(60, "blonde hair"), (61, "a cat")]
    applied = []

    def apply(changes, label):
        applied.append((changes, label))
        return len(changes), [], []
    dlg = rules_dialog.RemoveBannedDialog(lambda scope: captions, apply, 0, len(captions), ["blonde hair"])
    assert dlg.remove_btn.objectName() == "primary" and dlg.remove_btn.text() == "Remove"
    assert dlg.remove_btn.isEnabled()
    note = dlg.note.text()
    assert "60 of 62" in note and "1 would be empty, skipped" in note
    shown = dlg.preview.toPlainText()
    assert shown.startswith("a woman 0, blonde hair, smiling\n    \u2192 a woman 0, smiling")
    assert "a woman 59, blonde hair, smiling" in shown  # at least the first 50 are listed
    dlg.remove_btn.click()
    assert len(applied) == 1 and applied[0][1] == "remove banned words" and len(applied[0][0]) == 60
    assert "Changed 60" in dlg.note.text()


def test_remove_banned_dialog_with_nothing_to_remove_has_remove_off():
    dlg = rules_dialog.RemoveBannedDialog(lambda scope: [(0, "a cat")], lambda *a: (0, [], []), 0, 1, ["blonde hair"])
    assert not dlg.remove_btn.isEnabled() and "No caption" in dlg.note.text()


# ------------------------------------------------------------------ the window
def _window_with(win, tmp_path, items):
    paths = []
    for folder, name, caption in items:
        p = _image(tmp_path / folder / f"{name}.png")
        if caption is not None:
            (tmp_path / folder / f"{name}.txt").write_text(caption, encoding="utf-8")
        paths.append(p)
    win.model.add_paths(paths)
    QApplication.processEvents()
    return paths


def test_trigger_is_a_setting_saved_with_the_output_fields(win):
    assert DEFAULT_SETTINGS["trigger"] == "" and win.trigger.placeholderText() == "e.g. ohwx"
    win.trigger.setText(" ohwx ")
    assert win.current_settings()["trigger"] == "ohwx"
    assert [a.text() for a in win.a_recap.associatedObjects()[0].actions()][:3] == [
        "Caption All", "Caption Selected", "Re-caption flagged…"]


def test_preview_shows_the_first_selected_image_filled(win, tmp_path, monkeypatch):
    paths = _window_with(win, tmp_path, [("red_dress", "a_1", "x"), ("blue_coat", "b", "y")])
    shown = []
    monkeypatch.setattr(main_window.PreviewDialog, "exec", lambda self: shown.append(
        (self.windowTitle(), [b.toPlainText() for b in self.boxes])))
    win.sys_edit.setPlainText("System {folder}")
    win.user_edit.setPlainText("User {filename} {trigger}")
    win.trigger.setText("ohwx")
    win.prefix.setText("{trigger} ")
    win.suffix.setText(", {folder}")
    win.preview_prompt()  # nothing selected: the first image in the grid
    first, second = win.model.items[0]["path"], win.model.items[1]["path"]
    want = {paths[1]: ["System blue coat", "User b ohwx", "ohwx ", ", blue coat"],  # the grid lists blue_coat first
            paths[0]: ["System red dress", "User a 1 ohwx", "ohwx ", ", red dress"]}
    assert first == paths[1] and shown[-1][1] == want[first]
    win.grid.setCurrentIndex(win.proxy.index(1, 0))
    win.grid.selectionModel().select(win.proxy.index(1, 0), QItemSelectionModel.ClearAndSelect)
    win.preview_prompt()
    assert shown[-1][1] == want[second]


def test_preview_with_no_images_says_so(win, monkeypatch):
    said = []
    monkeypatch.setattr(main_window.QMessageBox, "information",
                        staticmethod(lambda parent, title, text, *a: said.append((title, text))))
    win.preview_prompt()
    assert said and said[0][0] == "Preview placeholders"


def _capture_jobs(win, monkeypatch):
    jobs = []
    monkeypatch.setattr(win, "_start_local_job", lambda rows, paths, system, user, s, label:
                        jobs.append((rows, paths, system, user, s, label)))
    return jobs


def test_recaption_flagged_picks_only_flagged_unchecked_images_of_the_grid(win, tmp_path, monkeypatch):
    cut = "A woman stands in a field. She is holding a"
    _window_with(win, tmp_path, [("a", "0", "fine, a cat"), ("a", "1", cut), ("a", "2", None),
                                 ("a", "3", "Sure, here is a caption: a cat."), ("a", "4", cut + " hat")])
    win.model.mark_checked([4])  # the user looked at it
    seen = []

    def fake_exec(self):
        seen.append((self.windowTitle(), self.tokens.value(), self.prompt.itemText(0), self.prompt.currentIndex()))
        return 1
    monkeypatch.setattr(RecaptionDialog, "exec", fake_exec)
    jobs = _capture_jobs(win, monkeypatch)
    win.s["max_tokens"] = 123
    win.recaption_flagged()
    assert seen == [("Re-caption flagged", 123, "Current prompt", 0)]
    rows, paths, system, user, s, label = jobs[0]
    assert rows == [1, 3] and [p[-5:] for p in paths] == ["1.png", "3.png"] and label == "re-captioning flagged"
    assert s["max_tokens"] == 123 and system == win.sys_edit.toPlainText()


def test_recaption_flagged_uses_the_chosen_prompt_and_token_limit_for_this_job_only(win, tmp_path, monkeypatch):
    _window_with(win, tmp_path, [("a", "1", "Sure, here is a caption: a cat.")])
    win.prompts.append({"name": "Mine", "system": "my {folder}", "user": " mine "})
    win.s["max_tokens"] = 400

    def fake_exec(self):
        self.prompt.setCurrentIndex(self.prompt.findText("Mine"))
        self.tokens.setValue(900)
        return 1
    monkeypatch.setattr(RecaptionDialog, "exec", fake_exec)
    jobs = _capture_jobs(win, monkeypatch)
    before = win.sys_edit.toPlainText()
    win.recaption_flagged()
    _, _, system, user, s, _ = jobs[0]
    assert (system, user, s["max_tokens"]) == ("my {folder}", "mine", 900)  # templates: the engine fills them
    assert win.s["max_tokens"] == 400 and win.sys_edit.toPlainText() == before  # nothing saved or changed


def test_recaption_flagged_with_nothing_flagged_or_a_cancelled_dialog(win, tmp_path, monkeypatch):
    jobs = _capture_jobs(win, monkeypatch)
    _window_with(win, tmp_path, [("a", "1", "fine, a cat")])
    monkeypatch.setattr(RecaptionDialog, "exec", lambda self: pytest.fail("no dialog when nothing is flagged"))
    win.recaption_flagged()
    assert win.statusBar().currentMessage() == "No flagged captions to re-caption" and jobs == []
    _window_with(win, tmp_path, [("a", "2", "Sure, here is a caption: a cat.")])
    monkeypatch.setattr(RecaptionDialog, "exec", lambda self: 0)
    win.recaption_flagged()
    assert jobs == []


def test_recaption_flagged_runs_as_a_normal_overwriting_job_and_one_undo_step(win, tmp_path, monkeypatch):
    paths = _window_with(win, tmp_path, [("a", "1", "Sure, here is a caption: a cat."),
                                         ("a", "2", "Sure, here is a caption: a dog.")])
    monkeypatch.setattr(RecaptionDialog, "exec", lambda self: 1)
    pending = []
    monkeypatch.setattr(win, "_launch_servers", lambda: pending.append(win.pending_job))
    win.s["skip_existing"] = True  # does not apply: the captions are overwritten like Caption Selected does
    win.skip.setChecked(True)
    win.recaption_flagged()
    job = pending[0]
    assert job[0] == paths and win.job_group is not None and win.a_stop.isEnabled()
    for p in paths:
        win._on_captioned(p, "A new caption.")
    assert [it["caption"] for it in win.model.items] == ["A new caption."] * 2
    assert win.job_group[1] == "re-captioning flagged" and len(win.model.history.undo) == 1


def test_remove_banned_dialog_does_not_apply_a_list_nobody_saw():
    captions = [(0, "a woman, blonde hair"), (1, "a cat")]
    applied = []
    dlg = rules_dialog.RemoveBannedDialog(lambda scope: list(captions), lambda c, label: applied.append(c) or (len(c), [], []),
                                          0, 2, ["blonde hair"])
    captions.append((2, "a man, blonde hair"))  # a captioning job delivered a caption while the dialog was open
    dlg.remove_btn.click()
    assert applied == [] and "changed since this preview" in dlg.note.text()
    assert "a man 2" not in dlg.preview.toPlainText() and "a man, blonde hair" in dlg.preview.toPlainText()
    dlg.remove_btn.click()  # now the list was seen
    assert [k for k, _ in applied[0]] == [0, 2]


def test_remove_words_only_counts_as_empty_when_just_separators_are_left():
    assert edits.remove_words("cat \U0001F431", ["cat"]) == ("\U0001F431", 1)
    assert edits.remove_words("cat, .", ["cat"]) == ("", 1)
    assert edits.remove_words("cat - !", ["cat"]) == ("", 1)


@pytest.mark.parametrize("text,word,want", [
    ("Ohwx, a woman", "ohwx", True), ("a woman, OHWX", "ohwx", True), ("ohwxs a woman", "ohwx", False),
    ("a gohwx", "ohwx", False), ("a_ohwx b", "ohwx", False), ("ohwxs and ohwx", "ohwx", True),
    ("a woman in a Red Dress.", "red dress", True), ("a red dresser", "red dress", False),
    ("a red  dress", "red dress", False), ("", "ohwx", False)])
def test_has_word(text, word, want):
    assert check.has_word(text, word) is want
    assert (check.missing_words(text, [word]) == []) is want


def test_per_image_required_words_are_quick():
    import time
    t0 = time.perf_counter()
    for i in range(20000):
        check.missing_words(f"photo{i}, a woman in a red dress", [f"photo{i}"])
    assert time.perf_counter() - t0 < 1.5
