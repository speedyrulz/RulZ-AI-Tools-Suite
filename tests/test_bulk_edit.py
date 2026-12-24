"""Bulk caption editing and the trigger word (webui.bulkedit), and the Dataset page's Bulk edit card. The page tests use
NiceGUI's user simulation, like test_webui_prepare."""
import json
import os
from types import SimpleNamespace

import pytest

from rulzmusic import runsettings, train
from rulzmusic.prep import health, store
from rulzmusic.prep.textlength import TextCheck
from rulzmusic.webui import bulkedit, dataset
from test_cli import CliFakeStage
from test_text_length import codes, make_song
from test_webui_dataset import wav

pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import ui  # noqa: E402

from test_webui_prepare import (anyio_backend, button_of, env, open_dataset, open_row, simulate,  # noqa: E402, F401
                                wait_until)


def caption(root, name, text):
    wav(root / f"{name}.wav")
    (root / f"{name}.caption.txt").write_text(text, encoding="utf-8", newline="")


def tree(root):
    """Every file with its bytes, but for the undo file's folder."""
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*")
            if p.is_file() and store.STORE_DIR not in p.parts}


def new_texts(plan):
    return {c.songs[0]: c.new for c in plan.changes}


def edited(text, *args, **kw):
    return bulkedit._editor(args[0], args[1], args[2] if len(args) > 2 else "", kw.get("match_case", False))[1](text)


@pytest.fixture
def ds(tmp_path):
    """UTF-8, UTF-16 with a BOM, cp1252 with CRLF, and a caption that is only in the JSON."""
    root = tmp_path / "ds"
    caption(root, "a", "Warm Piano, slow")
    wav(root / "b.wav")
    (root / "b.caption.txt").write_bytes("piano und Fl\u00f6te".encode("utf-16"))
    wav(root / "sub" / "c.wav")
    (root / "sub" / "c.caption.txt").write_bytes("caf\u00e9 piano\r\nzwei\r\n".encode("cp1252"))
    wav(root / "d.wav")
    (root / "d.json").write_bytes(b'{"caption": "piano solo",\r\n   "bpm": 120.0, "mine": [1, 2]}')
    caption(root, "e", "drums")
    return root


# ---- the texts ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text, args, want", [
    ("Warm Piano, piano", ("replace", "piano", "keys"), "Warm keys, keys"),
    ("a+b (x)", ("replace", "+b (", r"\1"), r"a\1x)"),  # literal, not a pattern
    ("slow, lofi, warm", ("remove", "lofi"), "slow, warm"),
    ("lofi, lofi, warm", ("remove", "lofi"), "warm"),
    ("slow, lofi", ("remove", " lofi, "), "slow"),
    ("a lofi beat", ("remove", "lofi"), "a beat"),
    ("slow beat, lofi. Warm", ("remove", "lofi"), "slow beat. Warm"),
    ("slow, lofi\nlofi, warm", ("remove", "lofi"), "slow\nwarm"),
    ("party art", ("remove", "art"), "party"),  # whole words
    ("a , b,, c, lofi", ("remove", "lofi"), "a , b,, c"),  # the rest is not tidied
    ("warm", ("start", "lofi"), "lofi, warm"),
    ("", ("start", "lofi"), "lofi"),
    ("warm", ("end", "lofi"), "warm, lofi"),
    ("A warm song.", ("end", "Slow."), "A warm song. Slow."),
    ("lofistyle", ("start", "lofi"), "lofi, lofistyle"),
])
def test_what_each_change_makes_of_a_caption(text, args, want):
    assert edited(text, *args) == want


def test_match_case_and_what_is_refused():
    assert edited("Piano piano", "replace", "piano", "keys", match_case=True) == "Piano keys"
    assert edited("Lofi, lofi beat", "remove", "lofi", match_case=True) == "Lofi, beat"
    for op, find in (("replace", ""), ("start", " ,"), ("end", ""), ("remove", " "), ("other", "x")):
        with pytest.raises(ValueError):
            edited("x", op, find)
    for op, text in (("start", "Lofi, warm"), ("end", "warm, Lofi")):
        with pytest.raises(ValueError, match="already"):
            edited(text, op, "lofi")


def test_a_plan_writes_nothing_and_keeps_to_the_songs_asked_for(ds):
    before = tree(ds)
    plan = bulkedit.plan_captions(ds, "replace", "piano", "keys", songs=["a.wav", "sub/c.wav", "e.wav"], unsaved=["a.wav"])
    assert new_texts(plan) == {"sub/c.wav": "caf\u00e9 keys\nzwei"}
    assert plan.skipped == [("a.wav", bulkedit.UNSAVED)]
    assert tree(ds) == before and not (ds / store.STORE_DIR).exists()
    gone = bulkedit.plan_captions(ds, "remove", "drums")
    assert not gone.changes and gone.skipped[0][0] == "e.wav" and "nothing would be left" in gone.skipped[0][1]


# ---- apply and undo ----------------------------------------------------------------------------------------------------

def test_apply_and_undo_restore_every_byte(ds):
    before = tree(ds)
    result = bulkedit.apply(ds, bulkedit.plan_captions(ds, "replace", "piano", "keys"))
    assert (result.done, result.skipped) == (4, [])
    captions = {r["rel"]: r["caption"] for r in dataset.load_songs(ds)}
    assert captions == {"a.wav": "Warm keys, slow", "b.wav": "keys und Fl\u00f6te", "sub/c.wav": "caf\u00e9 keys\nzwei",
                        "d.wav": "keys solo", "e.wav": "drums"}
    assert (ds / "d.json").read_bytes() == before["d.json"]  # the caption file wins over it
    assert bulkedit.last_change(ds) == {"label": 'Replace "piano" with "keys"', "songs": 4}
    result = bulkedit.undo(ds)
    assert (result.done, result.skipped) == (4, [])
    assert tree(ds) == before  # also: d.caption.txt is gone again
    assert bulkedit.last_change(ds) is None
    with pytest.raises(ValueError, match="no bulk change"):
        bulkedit.undo(ds)


def test_the_trigger_word_is_set_changed_taken_out_and_undone(ds):
    (ds / "a.json").write_text('{"custom_tag": "old", "bpm": 90, "mine": {"x": 1.50}}', encoding="utf-8")
    dataset.save_rights(ds, "own", "me")
    before = tree(ds)
    plan = bulkedit.plan_trigger(ds, "  rz  style ")
    assert {c.songs[0]: (c.old, c.new) for c in plan.changes}["a.wav"] == ("old", "rz style")
    assert bulkedit.apply(ds, plan).done == 5
    assert json.loads((ds / "a.json").read_text("utf-8")) == {"custom_tag": "rz style", "bpm": 90, "mine": {"x": 1.5}}
    assert json.loads((ds / "d.json").read_text("utf-8")) == {"caption": "piano solo", "bpm": 120.0, "mine": [1, 2],
                                                             "custom_tag": "rz style"}
    assert all(runsettings.read_sidecars(p)["custom_tag"] == "rz style" for p in runsettings.scan_dataset(ds))
    assert dataset.read_trigger(ds) == "rz style" and dataset.read_rights(ds)["note"] == "me"
    assert bulkedit.without_trigger(dataset.load_songs(ds), "rz style") == 0

    wav(ds / "new.wav")  # a song added later
    assert bulkedit.without_trigger(dataset.load_songs(ds), "rz style") == 1
    assert [c.songs for c in bulkedit.plan_trigger(ds, "rz style").changes] == [["new.wav"]]
    (ds / "new.wav").unlink()

    assert bulkedit.undo(ds).done == 5
    assert tree(ds) == before and dataset.read_trigger(ds) == ""

    bulkedit.apply(ds, bulkedit.plan_trigger(ds, "rz style"))
    (ds / "e.json").write_text('{"custom_tag": "its own"}', encoding="utf-8")
    assert bulkedit.apply(ds, bulkedit.plan_trigger(ds, "")).done == 4  # e.wav's own tag stays
    assert dataset.read_trigger(ds) == "" and "custom_tag" not in json.loads((ds / "a.json").read_text("utf-8"))
    assert json.loads((ds / "e.json").read_text("utf-8")) == {"custom_tag": "its own"}
    bulkedit.undo(ds)
    assert dataset.read_trigger(ds) == "rz style"
    with pytest.raises(ValueError, match="none to take out"):
        bulkedit.plan_trigger(ds / "sub", " ")


def test_undo_of_the_trigger_keeps_what_else_changed_in_the_datasets_file(ds):
    bulkedit.apply(ds, bulkedit.plan_trigger(ds, "rzone"))
    bulkedit.apply(ds, bulkedit.plan_trigger(ds, "rztwo"))
    dataset.write_held_out(ds, ["a.wav"])
    assert bulkedit.undo(ds).skipped == []
    assert json.loads((ds / dataset.RIGHTS_FILE).read_text("utf-8")) == {"held_out": ["a.wav"], "trigger": "rzone"}


def test_only_the_setting_is_saved_when_every_song_has_the_tag(ds):
    for name in ("a", "b", "sub/c", "d", "e"):
        (ds / f"{name}.json").write_text('{"custom_tag": "rz"}', encoding="utf-8")
    before = tree(ds)
    assert bulkedit.apply(ds, bulkedit.plan_trigger(ds, "rz")).done == 0
    assert dataset.read_trigger(ds) == "rz"
    bulkedit.undo(ds)
    assert tree(ds) == before


def tags(root):
    return {r["rel"]: r["tag"] for r in dataset.load_songs(root)}


def test_a_trigger_that_reaches_no_song_changes_nothing_and_keeps_the_last_undo(ds):
    first = tree(ds)
    bulkedit.apply(ds, bulkedit.plan_captions(ds, "replace", "piano", "keys"))
    plan = bulkedit.plan_trigger(ds, "rz")
    for r in dataset.load_songs(ds):  # what Prepare or a BPM Save does while the preview is open
        dataset.save_meta(r["path"], ds, "99", "")
    before = tree(ds)
    result = bulkedit.apply(ds, plan)
    assert result.done == 0 and {why for _, why in result.skipped} == {"changed since the preview"}
    assert tree(ds) == before and bulkedit.last_change(ds)["songs"] == 4
    assert bulkedit.undo(ds).done == 4
    assert {n: b for n, b in tree(ds).items() if n.endswith(".caption.txt")} == \
        {n: b for n, b in first.items() if n.endswith(".caption.txt")}

    plan = bulkedit.plan_trigger(ds, "rz", unsaved=list(tags(ds)))
    assert not plan.changes and len(plan.skipped) == 5
    before = tree(ds)
    assert bulkedit.apply(ds, plan).done == 0 and tree(ds) == before


def test_a_preview_of_an_older_trigger_word_is_refused(ds):
    plan = bulkedit.plan_trigger(ds, "rzone")
    bulkedit.apply(ds, bulkedit.plan_trigger(ds, "rztwo"))  # another tab
    before = tree(ds)
    with pytest.raises(ValueError, match="since the preview"):
        bulkedit.apply(ds, plan)
    assert tree(ds) == before and bulkedit.last_change(ds)["label"] == 'Trigger word "rztwo"'


def test_undo_puts_the_tag_back_and_keeps_what_else_changed_in_the_json(ds):
    (ds / "a.json").write_text('{"custom_tag": "old", "mine": 1}', encoding="utf-8")
    bulkedit.apply(ds, bulkedit.plan_trigger(ds, "rz"))
    for name in ("a", "b"):
        dataset.save_meta(ds / f"{name}.wav", ds, "99", "")
    (ds / "e.json").write_text('{"custom_tag": "my own"}', encoding="utf-8")
    result = bulkedit.undo(ds)
    assert result.done == 4 and result.skipped == [("e.wav", "changed or removed since the bulk change")]
    assert json.loads((ds / "a.json").read_text("utf-8")) == {"custom_tag": "old", "mine": 1, "bpm": 99}
    assert json.loads((ds / "b.json").read_text("utf-8")) == {"bpm": 99}
    assert tags(ds)["e.wav"] == "my own" and dataset.read_trigger(ds) == "" and bulkedit.last_change(ds) is None


def test_the_trigger_word_stays_set_while_a_song_that_was_left_out_has_it(ds):
    before = tree(ds)
    bulkedit.apply(ds, bulkedit.plan_trigger(ds, "rz"))
    result = bulkedit.undo(ds, unsaved=["a.wav"])
    assert result.done == 4 and result.skipped == [("a.wav", bulkedit.UNSAVED)]
    assert dataset.read_trigger(ds) == "rz" and bulkedit.last_change(ds)["songs"] == 1
    assert bulkedit.undo(ds).done == 1 and tree(ds) == before

    bulkedit.apply(ds, bulkedit.plan_trigger(ds, "rz"))
    tagged = tree(ds)
    assert bulkedit.apply(ds, bulkedit.plan_trigger(ds, "", unsaved=["a.wav"])).done == 4
    assert dataset.read_trigger(ds) == "rz" and tags(ds)["a.wav"] == "rz"
    assert bulkedit.undo(ds).done == 4 and tree(ds) == tagged
    bulkedit.apply(ds, bulkedit.plan_trigger(ds, "", unsaved=["a.wav"]))
    assert bulkedit.apply(ds, bulkedit.plan_trigger(ds, "")).done == 1
    assert dataset.read_trigger(ds) == "" and set(tags(ds).values()) == {""}


def test_a_caption_in_the_json_with_windows_line_endings_is_only_changed_by_a_match(tmp_path):
    wav(tmp_path / "a.wav")
    (tmp_path / "a.json").write_text(json.dumps({"caption": "one\r\ntwo"}), encoding="utf-8")
    assert bulkedit.plan_captions(tmp_path, "replace", "zzz", "q").changes == []
    assert bulkedit.plan_captions(tmp_path, "remove", "zzz").changes == []
    plan = bulkedit.plan_captions(tmp_path, "replace", "two", "three")
    assert new_texts(plan) == {"a.wav": "one\nthree"} and bulkedit.apply(tmp_path, plan).done == 1


def test_a_song_changed_after_the_preview_or_after_the_change_is_left_alone(ds):
    plan = bulkedit.plan_captions(ds, "replace", "piano", "keys")
    (ds / "a.caption.txt").write_text("mine now", encoding="utf-8")
    (ds / "d.json").write_text('{"caption": "another"}', encoding="utf-8")  # d.caption.txt still does not exist
    result = bulkedit.apply(ds, plan, unsaved=["b.wav"])
    assert result.done == 1 and dict(result.skipped) == {
        "a.wav": "changed since the preview", "b.wav": bulkedit.UNSAVED, "d.wav": "changed since the preview"}
    assert (ds / "a.caption.txt").read_text("utf-8") == "mine now" and not (ds / "d.caption.txt").exists()

    bulkedit.apply(ds, bulkedit.plan_captions(ds, "end", "warm"))
    (ds / "e.caption.txt").write_text("my edit", encoding="utf-8")
    (ds / "d.caption.txt").unlink()
    result = bulkedit.undo(ds, unsaved=["b.wav"])
    assert result.done == 2 and {s for s, _ in result.skipped} == {"b.wav", "e.wav"}
    assert (ds / "e.caption.txt").read_text("utf-8") == "my edit" and not (ds / "d.caption.txt").exists()
    assert (ds / "a.caption.txt").read_text("utf-8") == "mine now"
    assert bulkedit.last_change(ds)["songs"] == 1  # b.wav, whose edits were not saved, can still be put back
    assert bulkedit.undo(ds).done == 1
    assert dataset.load_songs(ds)[1]["caption"] == "piano und Fl\u00f6te"


def test_songs_that_share_a_sidecar_are_one_change(tmp_path):
    root = tmp_path / "ds"
    caption(root, "song", "warm")
    (root / "song.mp3").write_bytes(b"x")
    plan = bulkedit.plan_captions(root, "end", "slow", songs=["song.wav"])
    assert [c.songs for c in plan.changes] == [["song.mp3", "song.wav"]]
    assert bulkedit.plan_captions(root, "end", "slow", unsaved=["song.mp3"]).changes == []
    assert bulkedit.without_trigger(dataset.load_songs(root), "rz") == len(bulkedit.plan_trigger(root, "rz").changes) == 1
    result = bulkedit.apply(root, plan)
    assert (result.done, result.skipped) == (1, [])
    assert bulkedit.undo(root).skipped == [] and (root / "song.caption.txt").read_bytes() == b"warm"


def test_a_crash_halfway_can_be_undone(ds, monkeypatch):
    before = tree(ds)
    real, calls = store.atomic_write, []

    def crash(path, payload):
        calls.append(path)
        if len(calls) == 3:
            raise KeyboardInterrupt
        real(path, payload)

    plan = bulkedit.plan_trigger(ds, "rz")
    with monkeypatch.context() as m:
        m.setattr(bulkedit, "atomic_write", crash)
        with pytest.raises(KeyboardInterrupt):
            bulkedit.apply(ds, plan)
    assert tree(ds) != before
    assert dataset.read_trigger(ds) == ""  # the setting comes last
    result = bulkedit.undo(ds)
    assert (result.done, result.skipped) == (2, []) and tree(ds) == before


def test_a_file_that_cannot_be_written_is_named_and_the_last_undo_stays(ds, monkeypatch):
    bulkedit.apply(ds, bulkedit.plan_captions(ds, "end", "live"))
    real = store.atomic_write
    locked = {"a.caption.txt", "e.caption.txt"}

    def refuse(path, payload):
        if path.name in locked:
            raise PermissionError("in use")
        real(path, payload)

    with monkeypatch.context() as m:
        m.setattr(bulkedit, "atomic_write", refuse)
        result = bulkedit.apply(ds, bulkedit.plan_captions(ds, "start", "lofi", songs=["a.wav", "e.wav"]))
        assert result.done == 0 and len(result.skipped) == 2 and "in use" in result.skipped[0][1]
        assert bulkedit.last_change(ds)["label"] == 'Add "live" to the end'
        result = bulkedit.undo(ds)
        assert result.done == 3 and "in use" in result.skipped[0][1]
    assert bulkedit.last_change(ds)["songs"] == 2
    assert bulkedit.undo(ds).done == 2


def test_damaged_files_are_refused_or_named_not_replaced(ds):
    (ds / "a.json").write_text("{broken", encoding="utf-8")
    (ds / "e.json").write_text("[1]", encoding="utf-8")
    plan = bulkedit.plan_trigger(ds, "rz")
    assert [s for s, _ in plan.skipped] == ["a.wav", "e.wav"] and len(plan.changes) == 3
    (ds / dataset.RIGHTS_FILE).write_text("{broken", encoding="utf-8")
    before = tree(ds)
    with pytest.raises(ValueError, match="not valid JSON"):
        bulkedit.apply(ds, plan)
    assert tree(ds) == before


def test_a_damaged_or_foreign_undo_file_is_set_aside_and_never_followed(ds, tmp_path):
    outside = tmp_path / "x.json"
    outside.write_text("keep", encoding="utf-8")
    undo = ds / store.STORE_DIR / bulkedit.UNDO_FILE
    undo.parent.mkdir()
    entry = {"songs": ["a.wav"], "before": "aGk=", "after": bulkedit._hash(b"keep")}
    for text in ("{", '{"version": 1}', *(json.dumps({"version": 1, "label": "x", "entries": [{**entry, "file": f}]})
                                          for f in ("../x.json", str(outside), "a.wav"))):
        undo.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError):
            bulkedit.undo(ds)
        with pytest.raises(ValueError):
            bulkedit.last_change(ds)
    assert outside.read_text("utf-8") == "keep"
    assert bulkedit.apply(ds, bulkedit.plan_captions(ds, "end", "live")).done == 5
    assert [p for p in os.listdir(undo.parent) if ".corrupt-" in p] and bulkedit.undo(ds).done == 5


# ---- training ----------------------------------------------------------------------------------------------------------

def test_only_the_songs_that_changed_are_encoded_again(ds):
    cfg = SimpleNamespace(dataset=str(ds), probes=None, cache_dir=None, family="fake", model={})

    def encoded():
        stage = CliFakeStage()
        train.encode_dataset(cfg, None, stage)
        return sorted(stage.built)

    assert len(encoded()) == 5 and encoded() == []
    bulkedit.apply(ds, bulkedit.plan_captions(ds, "replace", "drums", "bass"))
    assert encoded() == ["e.wav"]
    bulkedit.apply(ds, bulkedit.plan_trigger(ds, "rz"))
    assert len(encoded()) == 5
    wav(ds / "new.wav")
    encoded()
    bulkedit.apply(ds, bulkedit.plan_trigger(ds, "rz"))
    assert encoded() == ["new.wav"]


def test_the_length_check_counts_the_trigger_word(tmp_path):
    for family in ("acestep15", "stableaudio3"):
        root = tmp_path / family
        make_song(root, caption="warm pad " * 60)
        check = TextCheck(family, hf_cache_dir=str(tmp_path / "hf"))
        assert "long_caption" not in codes(health.check_folder(root, text=check))
        bulkedit.apply(root, bulkedit.plan_trigger(root, "rzverylongword" * 40))
        assert "long_caption" in codes(health.check_folder(root, text=check))


def test_prepare_sees_a_bulk_edited_caption_as_the_users_text(tmp_path):
    from rulzmusic import prepare

    audio = wav(tmp_path / "a.wav")
    record = {"fields": {}}
    assert prepare.apply_value(tmp_path, audio, record, "caption", "made text", "acestep-captioner", True) == "written"
    bulkedit.apply(tmp_path, bulkedit.plan_captions(tmp_path, "end", "slow"))
    assert prepare.apply_value(tmp_path, audio, record, "caption", "made text", "acestep-captioner", True) == "suggested"
    assert (tmp_path / "a.caption.txt").read_text("utf-8") == "made text, slow\n"


# ---- the page ----------------------------------------------------------------------------------------------------------

def set_value(user, marker, value):
    next(iter(user.find(marker=marker).elements)).set_value(value)


@pytest.mark.anyio
async def test_preview_apply_and_undo_on_the_page(env):
    ds = env["ds"]
    (ds / "two.caption.txt").write_text("my drums", encoding="utf-8")
    before = tree(ds)
    async with simulate() as user:
        await open_dataset(user, env)
        await user.should_see("Bulk edit")
        await user.should_not_see(marker="bulk-undo")
        set_value(user, "bulk-find", "my")
        set_value(user, "bulk-replace", "a")
        user.find(marker="bulk-preview").click()
        await user.should_see("a own caption", retries=50)
        await user.should_see("Apply to 2 songs")
        assert tree(ds) == before
        set_value(user, "bulk-find", "caption")  # another change: the old preview is gone
        await user.should_not_see("Apply to 2 songs")

        await open_row(user)  # edits not saved: the song is left out
        next(iter(user.find(kind=ui.textarea, content="my own caption").elements)).set_value("typing")
        set_value(user, "bulk-find", "my")
        user.find(marker="bulk-preview").click()
        await user.should_see(bulkedit.UNSAVED, retries=50)
        user.find(marker="bulk-apply").click()
        await user.should_see("Undo last bulk change", retries=50)
        await user.should_see('Replace "my" with "a": 1 song.')
        assert (ds / "two.caption.txt").read_text("utf-8") == "a drums\n"
        await user.should_see("a drums", retries=50)  # the table shows it
        assert (ds / "one.caption.txt").read_text("utf-8") == "my own caption"
        await user.should_see(kind=ui.textarea, content="typing")

        user.find(marker="bulk-undo").click()
        assert await wait_until(lambda: tree(ds) == before)
        await user.should_not_see(marker="bulk-undo", retries=50)
        await user.should_see("my drums", retries=50)


@pytest.mark.anyio
async def test_the_trigger_word_on_the_page(env):
    ds = env["ds"]
    async with simulate() as user:
        await open_dataset(user, env)
        set_value(user, "bulk-trigger", "rzstyle")
        user.find(marker="bulk-trigger-preview").click()
        await user.should_see("Apply to 2 songs", retries=50)
        user.find(marker="bulk-apply").click()
        await user.should_see('"rzstyle" is set. Every song has it.', retries=50)
        assert json.loads((ds / "two.json").read_text("utf-8")) == {"custom_tag": "rzstyle"}
        await user.should_not_see(marker="bulk-trigger-missing")

        (ds / "two.json").unlink()
        await user.open("/dataset")
        await user.should_see('"rzstyle" is set. 1 song does not have it.', retries=50)
        user.find(marker="bulk-trigger-missing").click()
        await user.should_see("Apply to 1 song", retries=50)
        user.find(marker="bulk-apply").click()
        assert await wait_until(lambda: (ds / "two.json").exists())
        await user.should_see("Every song has it.", retries=50)

        set_value(user, "bulk-trigger", "")
        user.find(marker="bulk-trigger-preview").click()
        await user.should_see("(no trigger word)", retries=50)
        user.find(marker="bulk-apply").click()
        assert await wait_until(lambda: dataset.read_trigger(ds) == "")
        user.find(marker="bulk-undo").click()
        assert await wait_until(lambda: dataset.read_trigger(ds) == "rzstyle")
        await user.should_see("Every song has it.", retries=50)
        folder = next(iter(user.find(kind=ui.input, content="Dataset folder").elements))
        folder.set_value(str(ds / "gone"))  # nothing of the old folder is offered for the new one
        user.find(kind=ui.input, content="Dataset folder").trigger("blur")
        await user.should_not_see("is set.", retries=50)
        user.find(marker="bulk-trigger-preview").click()
        await user.should_see("Choose a dataset folder with songs first.", retries=50)
        await user.should_not_see(marker="bulk-undo")


@pytest.mark.anyio
async def test_the_page_does_not_say_every_song_has_the_word_when_songs_were_left_out(env):
    ds = env["ds"]
    async with simulate() as user:
        await open_dataset(user, env)
        for name in ("one", "two"):
            (ds / f"{name}.json").write_text("[1]", encoding="utf-8")
        set_value(user, "bulk-trigger", "rz")
        user.find(marker="bulk-trigger-preview").click()
        await user.should_see("2 songs left alone", retries=50)
        await user.should_see('Trigger word "rz": nothing to change.')
        await user.should_not_see(marker="bulk-apply")
        for name in ("one", "two"):
            (ds / f"{name}.json").write_text('{"custom_tag": "rz"}', encoding="utf-8")
        user.find(marker="bulk-trigger-preview").click()
        await user.should_see("every song has it already.", retries=50)
        user.find(marker="bulk-apply").click()
        assert await wait_until(lambda: dataset.read_trigger(ds) == "rz")
        for name in ("one", "two"):
            (ds / f"{name}.json").unlink()
        await user.should_see("is set.", retries=50)
        set_value(user, "bulk-trigger", "")
        user.find(marker="bulk-trigger-preview").click()
        await user.should_see("no song has it.", retries=50)
        await user.should_see("Take it out of the dataset")
        user.find(marker="bulk-apply").click()
        assert await wait_until(lambda: dataset.read_trigger(ds) == "")


@pytest.mark.anyio
async def test_the_filter_limits_the_change_and_a_running_job_blocks_it(env, monkeypatch):
    ds = env["ds"]
    (ds / "two.caption.txt").write_text("my drums", encoding="utf-8")
    async with simulate() as user:
        await open_dataset(user, env)
        user.find(kind=ui.input, content="Filter by file name").type("drums")
        set_value(user, "bulk-op", "end")
        set_value(user, "bulk-scope", "shown")
        set_value(user, "bulk-find", "slow")
        user.find(marker="bulk-preview").click()
        await user.should_see("Apply to 1 song", retries=50)
        with monkeypatch.context() as m:
            m.setattr(env["state"].prep, "is_running", lambda: True)
            user.find(marker="bulk-apply").click()
            await user.should_see("A dataset preparation job is running", retries=50)
        assert (ds / "two.caption.txt").read_text("utf-8") == "my drums"
        user.find(marker="bulk-apply").click()
        assert await wait_until(lambda: (ds / "two.caption.txt").read_text("utf-8") == "my drums, slow\n")
        assert (ds / "one.caption.txt").read_text("utf-8") == "my own caption"
