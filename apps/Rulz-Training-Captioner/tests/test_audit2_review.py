"""What an independent review of the second 2026-12 audit's fixes found: typed text that was kept or thrown away, a
stale Settings draft, clip lengths, a prefix before a comma, a model that fails on everything, late Destroy."""
import pytest
from PySide6.QtWidgets import QApplication

from captioner import backend, rulz_job as rj, vast, video
from captioner.model import ERROR
from test_audit2_data import _close_box, _file, _open_box, _type, locked  # noqa: F401 - the fixture
from test_audit2_jobsui import REFUSED, _settings, new, step  # noqa: F401
from test_audit2_vast import FakeApi, a_run, journal, line, make_engine, no_network, run_of  # noqa: F401
from test_review_undo import _add, _model


# ------------------------------------------------------------------ text typed by hand
def test_a_box_left_empty_does_not_empty_a_file_written_meanwhile(tmp_path):
    m = _model(tmp_path, [None])
    (tmp_path / "0.txt").write_text("a tagger wrote this", encoding="utf-8")
    _type(m, 0, "")
    assert _file(tmp_path, 0) == "a tagger wrote this"


def test_text_discarded_in_the_preview_does_not_come_back(win, tmp_path, boxes, locked):  # noqa: F811
    _add(win, tmp_path, ["old"])
    win._open_preview(win.proxy.index(0, 0))
    w = win._preview
    w.edit.setPlainText("typed")
    w.edit.document().setModified(True)
    w.close()
    w.close()  # the fixture answers Yes: close without saving
    QApplication.processEvents()
    locked[0] = False
    ed = _open_box(win)
    assert ed.toPlainText() == "old"
    _close_box(win, ed)
    assert _file(tmp_path, 0) == "old"


@pytest.mark.parametrize("still_locked", [False, True])
def test_a_job_does_not_replace_kept_text(win, tmp_path, boxes, monkeypatch, locked, still_locked):  # noqa: F811
    said = []
    monkeypatch.setattr(win, "_log", said.append)
    _add(win, tmp_path, ["old"])
    path = win.model.items[0]["path"]
    win._begin_job([0], win.engine, "captioning")
    _close_box(win, _open_box(win, typed="typed"))
    locked[0] = still_locked
    assert win._on_captioned(path, "from the model") is True
    log = "\n".join(said)
    assert "Kept your edit" in log and "from the model" in log
    if still_locked:
        assert _file(tmp_path, 0) == "old" and win.model.items[0]["status"] == ERROR
        assert _open_box(win).toPlainText() == "typed"
    else:
        assert _file(tmp_path, 0) == "typed"
    assert boxes == ["Save failed"]  # only the one for the typing itself


def test_kept_text_that_cannot_be_checked_counts_as_failed(win, tmp_path, boxes, monkeypatch, locked):  # noqa: F811
    _add(win, tmp_path, ["old"])
    path = win.model.items[0]["path"]
    win._begin_job([0], win.engine, "captioning")
    _close_box(win, _open_box(win, typed="typed"))

    def unreadable(row):
        raise RuntimeError("Could not read it")
    monkeypatch.setattr(win.model, "changed_on_disk", unreadable)
    assert win._on_captioned(path, "from the model") is True
    assert win.failures == 1 and win.model.items[0]["status"] == ERROR


def test_a_recovered_caption_does_not_replace_kept_text(win, tmp_path, boxes, locked):  # noqa: F811
    _add(win, tmp_path, ["old"])
    path = win.model.items[0]["path"]
    win.vast._hashes = {path: vast.text_hash("old")}
    _close_box(win, _open_box(win, typed="typed"))
    locked[0] = False
    assert win._on_recovered(path, "from vast.ai") is True
    assert _file(tmp_path, 0) == "typed"


def test_clear_list_stops_when_the_open_box_cant_be_saved(win, tmp_path, boxes, locked):  # noqa: F811
    _add(win, tmp_path, ["old"])
    ed = _open_box(win, typed="typed")
    win.clear_list()
    assert len(win.model.items) == 1 and ed.toPlainText() == "typed"


# ------------------------------------------------------------------ the new look's Settings draft
def test_two_page_size_steps_in_a_row_leave_no_stale_draft(new):  # noqa: F811
    before = new.s["max_tokens"]
    _settings(new).maxtok.setValue(777)
    new._side_after = "settings"
    new.set_page_size(100)
    new.set_page_size(110)  # no _side_after of its own: the first rebuild used it up
    assert new.frame.side_name == "settings" and new.frame.settings_form.maxtok.value() == 777
    new.frame.close_side()
    assert _settings(new).maxtok.value() == before


# ------------------------------------------------------------------ clips and revising
def test_a_clips_own_duration_tag_beats_a_language_one():
    def dur(tags, whole="8.0"):
        return video.parse_probe({"streams": [{"tags": tags}], "format": {"duration": whole}}).duration
    assert dur({"DURATION-eng": "00:00:02.0", "DURATION": "00:00:07.5"}) == 7.5
    assert dur({"DURATION-eng": "00:00:02.0", "DURATION-deu": "00:00:06.0"}) == 6.0
    assert dur({"DURATION-eng": "00:00:02.0"}) == 2.0


@pytest.mark.parametrize("caption, prefix, want", [
    ("ohwx, a man in a hat", "ohwx ", "a man in a hat"),
    ("Film still. A man", "Film still ", "A man"),
    ("photograph of a man", "photo ", "photograph of a man"),
    ("photo-realistic man", "photo ", "photo-realistic man"),
])
def test_a_prefix_is_taken_off_before_a_comma_but_not_inside_a_word(caption, prefix, want):
    assert backend.caption_to_revise(caption, prefix) == want


# ------------------------------------------------------------------ the workflow step
def test_a_model_that_fails_on_every_picture_left_leaves_none_out(step):  # noqa: F811
    step.pictures(10, captions={f"{i:04d}": "my own words" for i in range(1, 6)})
    good = dict(step.answers)
    step.answers = {k: [REFUSED] for k in good}
    with pytest.raises(rj.JobError) as e:  # 5 of 10 fail: not more than half, but all that were asked
        step.go()
    assert e.value.code == "failed"
    step.answers = good  # the model is put right: a Resume asks for them again
    assert all(i["state"] == "done" for i in step.go().values())


def test_pictures_that_fail_again_on_a_second_start_are_left_out(step):  # noqa: F811
    step.pictures(10, captions={f"{i:04d}": "my own words" for i in range(1, 6)})
    for i in range(6, 11):
        step.answers[f"{i:04d}"] = [REFUSED]
    with pytest.raises(rj.JobError):
        step.go()
    items = step.go()  # else the step could never be finished
    assert sorted(k for k, i in items.items() if i["state"] == "left-out") == [f"{i:04d}" for i in range(6, 11)]


# ------------------------------------------------------------------ vast.ai
def _guarded(e, run):
    e._begin(run["run_id"], True)
    e._guard(e.run_recover, run, "k", "download")


def test_destroy_picked_during_a_start_that_fails_is_done(tmp_path):
    api = FakeApi("exited")
    api.start_ok = False
    e = make_engine(api)
    accepted = []
    api.on_stop = lambda: accepted.append(e.cancel("destroy"))
    vast.save_run(a_run(tmp_path))
    _guarded(e, a_run(tmp_path))
    assert accepted == [True] and api.calls == [("start", 77), ("stop", 77), ("destroy", 77)]
    assert run_of("v1")["state"] == "closed" and e.stop_reason == "" and not e.active
    assert e.cancel("destroy") is False


def test_a_destroy_that_failed_is_not_asked_twice(tmp_path):
    api = FakeApi()
    api.destroy = lambda ident: api.calls.append(("destroy", ident))  # not confirmed
    e = make_engine(api)
    vast.save_run(a_run(tmp_path))
    e._begin("v1", True)
    e.cancel("destroy")
    e._guard(e.run_recover, a_run(tmp_path), "k", "destroy")
    assert api.calls == [("destroy", 77)] and "could not be confirmed" in e.stop_reason


def test_nothing_is_started_when_an_image_has_only_an_error(tmp_path):
    api = FakeApi("exited")
    e = make_engine(api)
    run = a_run(tmp_path)
    journal(run, b'{"id": "000000", "content": null, "finish_reason": null, "error": "HTTP 400"}\n')
    vast.save_run(run)
    _guarded(e, run)
    assert api.calls == [("stop", 77)] and vast.open_runs()  # never destroyed by itself
    assert "download the rest" not in e.stop_reason and "destroy it" in e.stop_reason
