"""The token limit of the caption check: the estimate, the "too long" flag, its setting and Re-caption flagged."""
import time

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QDialogButtonBox

from captioner import check, config, tokens
from captioner.model import ERROR, ImageModel
from captioner.prompt_dialogs import RecaptionDialog
from captioner.settings_dialog import SettingsDialog

# 110 different words, so nothing but the length is wrong with it
LONG = ", ".join(f"{a} {b}" for a in ("red", "blue", "green", "black", "white") for b in (
    "dress", "coat", "hat", "bag", "shoe", "scarf", "belt", "ring", "chair", "table", "door"))


def test_estimate_splits_as_clip_does():
    assert tokens.estimate("") == tokens.estimate("   \n ") == 0
    assert tokens.estimate("a cat") == 2
    assert tokens.estimate("A CAT.") == 3
    assert tokens.estimate("2024") == 4  # every digit on its own
    assert tokens.estimate("she's") == 2
    assert tokens.estimate("cat... !") == 3  # a run of punctuation is one token
    assert tokens.estimate("zxqv") > 1  # a made-up word is cut in pieces
    assert tokens.estimate("Zürich") > tokens.estimate("Zurich")
    assert tokens.estimate("东京塔") >= 6  # CLIP stores these byte by byte
    assert tokens.estimate("cafe\u0301") == tokens.estimate("café")  # the same text, composed or not


@pytest.mark.parametrize("text,real", [  # counted with openai/clip-vit-large-patch14
    ("A woman with long brown hair is standing in a sunlit kitchen, holding a white ceramic mug and smiling at "
     "the camera.", 25),
    ("outdoors, sky, day, cloud, tree, blue sky, no humans, grass, building, scenery, mountain", 23),
    ("Black cat with a white bib stretching on a windowsill; rain streaks the glass behind it.", 19),
])
def test_estimate_stays_near_the_real_count_and_does_not_fall_far_under(text, real):
    assert real - 2 <= tokens.estimate(text) <= real * 1.3 + 2


def test_the_limit_counts_start_and_end_at_sdxl_only_and_a_missing_trigger():
    text = "a cat " * 10
    assert check.token_count(text, 100) == 20
    assert check.token_count(text, check.SDXL_LIMIT) == 22
    assert check.token_count(text, check.MGIT_LIMIT) == 20
    assert check.token_count(text, 100, "ohwx") == 20 + tokens.estimate("ohwx") + 1  # and its comma
    assert check.token_count("ohwx, " + text, 100, "ohwx") == check.token_count("ohwx, " + text, 100)


def test_a_long_caption_is_flagged_only_with_a_limit():
    assert check.inspect(LONG)[0] == []
    issues = check.inspect("a cat, a dog, a red hat", limit=5)[0]
    n = tokens.estimate("a cat, a dog, a red hat")
    assert issues == [("toolong", f"about {n} tokens, the limit is 5 (estimate)")]
    assert check.inspect("a cat", limit=2)[0] == []  # at the limit is not over it
    assert check.CODES[-1] == "toolong" and check.TAGS["toolong"] == "too long"
    assert check.only_too_long(issues) and not check.only_too_long([]) and not check.only_too_long(
        [("cut", ""), ("toolong", "")])


def test_off_costs_nothing(monkeypatch):
    monkeypatch.setattr(tokens, "estimate", lambda _t: pytest.fail("counted with the limit off"))
    check.inspect(LONG, trigger="ohwx")


def test_counting_20000_captions_is_quick():
    t0 = time.perf_counter()
    for i in range(20_000):
        tokens.estimate(f"photo {i} of a woman in a red dress, standing in a sunlit kitchen with a white mug")
    assert time.perf_counter() - t0 < 3


def _model(tmp_path, items):
    paths = []
    for folder, name, caption in items:
        d = tmp_path / folder
        d.mkdir(exist_ok=True)
        img = QImage(8, 8, QImage.Format_RGB32)
        img.fill(0)
        assert img.save(str(d / f"{name}.png"))
        (d / f"{name}.txt").write_text(caption, encoding="utf-8")
        paths.append(str(d / f"{name}.png"))
    m = ImageModel()
    m.add_paths(paths)
    return m


def _row(m, name):
    return next(r for r, it in enumerate(m.items) if it["path"].replace("\\", "/").endswith(f"/{name}.png"))


def test_the_model_flags_and_unflags_with_the_limit_and_leaves_checked_ones_quiet(tmp_path):
    m = _model(tmp_path, [("x", "long", LONG), ("x", "short", "a cat")])
    long, short = _row(m, "long"), _row(m, "short")
    m.set_review_options(limit=77)
    m.recheck()
    assert m.review == 1 and m.data(m.index(long), Qt.UserRole + 4) == "too long" and m.only_too_long(long)
    assert "(estimate)" in m.data(m.index(long), Qt.ToolTipRole) and not m.only_too_long(short)
    m.set_review_options(limit=77, skip=["toolong"])
    m.recheck()
    assert m.review == 0
    m.set_review_options(limit=256)
    m.recheck()
    assert m.review == 0
    m.set_review_options(limit=77, banned=["dress"])
    m.recheck()
    assert not m.only_too_long(long)
    m.set_review_options(limit=77)
    m.items[long]["status"] = ERROR
    m.recheck()
    assert not m.only_too_long(long)  # a failed image is more than long
    m.items[long]["status"] = "idle"
    m.mark_checked([long])
    assert m.review == 0
    assert (tmp_path / "x" / "long.txt").read_text(encoding="utf-8") == LONG


def test_the_trigger_is_counted_per_folder_and_in_the_preview_note(tmp_path):
    caption = "a cat on the mat by an old red door with two small pots of tea and a cup"
    n = tokens.estimate(caption)
    m = _model(tmp_path, [("plain", "p", caption), ("own", "o", caption)])
    p, o = _row(m, "p"), _row(m, "o")
    assert m.token_note(p) == ""  # off
    from captioner import folder_settings
    table = {folder_settings.key_of(tmp_path / "own"): folder_settings.new_entry(tmp_path / "own", trigger="")}
    m.set_review_options(trigger="ohwx", folders=table, limit=n + 1, skip=["duplicate"])
    m.recheck()
    assert m.only_too_long(p) and not m.only_too_long(o)
    assert m.token_note(p) == f"about {check.token_count(caption, n + 1, 'ohwx')} of {n + 1} tokens"
    assert m.token_note(o) == f"about {n} of {n + 1} tokens"
    assert m.token_note(o, "a dog") == f"about 2 of {n + 1} tokens"  # text being typed
    assert m.token_note(o, "  ") == ""


def test_settings_offer_what_you_train_for(tmp_path, monkeypatch):
    assert config.DEFAULT_SETTINGS["token_limit"] == 0
    for stored, label, shown in ((0, "Off", False), (77, "SDXL (77 tokens)", False),
                                 (256, "MGIT (256 tokens)", False), (500, "Custom", True)):
        d = SettingsDialog(dict(config.DEFAULT_SETTINGS, token_limit=stored))
        assert d.train_for.currentText() == label and d.custom_limit.isHidden() is not shown
        assert d.result_settings()["token_limit"] == stored
    d.train_for.setCurrentIndex(d.train_for.findText("Custom"))
    d.custom_limit.setValue(120)
    assert d.result_settings()["token_limit"] == 120
    d = SettingsDialog(dict(config.DEFAULT_SETTINGS, token_limit=-5))
    assert d.result_settings()["token_limit"] == 0


def _head_and_ok(d):
    return d.head.text(), d.buttons.button(QDialogButtonBox.Ok).isEnabled()


def test_recaption_dialog_asks_about_the_only_too_long_ones():
    d = RecaptionDialog(3, [], 400)
    assert d.long_box is None and d.include_too_long is False
    assert _head_and_ok(d) == ("Re-caption 3 flagged images", True)
    d = RecaptionDialog(1, [], 400, too_long=2)
    assert d.long_box.text() == "Also re-caption 2 that are only too long" and not d.include_too_long
    assert _head_and_ok(d) == ("Re-caption 1 flagged image", True)
    d.long_box.setChecked(True)
    assert d.include_too_long and _head_and_ok(d) == ("Re-caption 3 flagged images", True)
    d = RecaptionDialog(0, [], 400, too_long=1)  # nothing is replaced that was not asked for
    assert not d.include_too_long and d.long_box.text() == "Also re-caption 1 that is only too long"
    assert _head_and_ok(d) == ("Re-caption 0 flagged images", False)
    d.long_box.setChecked(True)
    assert _head_and_ok(d) == ("Re-caption 1 flagged image", True)
