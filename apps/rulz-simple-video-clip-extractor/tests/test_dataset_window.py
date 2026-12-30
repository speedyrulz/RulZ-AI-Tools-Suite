"""Notes, "Export as dataset" and "Save sound as WAV" in the main window: their menus and dialogs, what they refuse,
what they say at the end, and that they leave the clip list as it was.

Run with:  python -m pytest tests   (from the app folder, inside its .venv).
CPU only: libx264 stands in for the NVENC encoder.
"""
import json
import os
import re
import wave

import pytest

from test_core import APP  # noqa: F401  (sets up Qt, the settings file and sys.path)
from test_dataset import everything
from test_edit_listed_clip import _menu
from test_frame_model_window import _open, _wait, boxes, make_window, own_settings, window  # noqa: F401
from test_open_gop_cuts import _ffmpeg

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QDialog, QMenu  # noqa: E402

from simplecut import app as appmod, dataset, defaults, sound  # noqa: E402
from simplecut.cliplist import DONE, PENDING, RUNNING, ClipEntry, ClipList, store_path  # noqa: E402
from simplecut.datasetdialog import DatasetDialog, NoteDialog  # noqa: E402
from simplecut.export import ExportJob, make_export_job  # noqa: E402
from simplecut.probe import have_ffmpeg  # noqa: E402

pytestmark = pytest.mark.skipif(not have_ffmpeg(), reason="ffmpeg not on PATH")


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    """video(name, seconds, sound): 30 fps, a keyframe every second."""
    d, made = tmp_path_factory.mktemp("window"), {}

    def get(name="woman", seconds=4, with_sound=True):
        if name not in made:
            made[name] = str(d / f"{name}.mp4")
            _ffmpeg("-f", "lavfi", "-i", f"testsrc2=size=160x96:rate=30:duration={seconds}",
                    *(["-f", "lavfi", "-i", f"sine=duration={seconds}"] if with_sound else []), "-c:v", "libx264", "-g",
                    "30", "-keyint_min", "30", "-sc_threshold", "0", "-pix_fmt", "yuv420p", "-c:a", "aac", made[name])
        return made[name]
    return get


@pytest.fixture
def out(tmp_path, monkeypatch):
    """The output folder."""
    p = tmp_path / "exports"
    p.mkdir()
    monkeypatch.setattr(appmod, "output_dir", lambda: str(p))
    return p


@pytest.fixture
def listed(window, video, out, monkeypatch):  # noqa: F811
    """The window with four clips of a second each in its list; encodes run on the processor."""
    monkeypatch.setattr(appmod, "output_dir", lambda: str(out))     # (make_window has set another)

    def make(info, start, end, path, s, parent=None):
        job = make_export_job(info, start, end, path, s, parent)
        assert isinstance(job, ExportJob)
        c = job.cmds[-1]
        i = c.index("-c:v")
        job.cmds = [c[:i] + ["-c:v", "libx264", "-qp", "0"] + c[c.index("-pix_fmt", i):]]
        return job
    monkeypatch.setattr(dataset, "make_export_job", make)
    _open(window, video())
    for i in range(4):
        window.clips.entries.append(ClipEntry(float(i), i + 1.0))
    window._refresh_clips()
    return window


def answer(monkeypatch, cls, change=None, accept=True, during=None):
    """Answer a dialog; the dialogs that were shown, as `change` returned them."""
    seen = []

    def run(dlg):
        seen.append(change(dlg) if change is not None else None)
        if during is not None:
            during()
        return QDialog.Accepted if accept else QDialog.Rejected
    monkeypatch.setattr(cls, "exec", run)
    return seen


def note(monkeypatch, w, entries, text, **kw):
    """Give clips a note; what the dialog showed at first."""
    def change(dlg):
        before = dlg.text()
        dlg.edit.setPlainText(text)
        return before
    seen = answer(monkeypatch, NoteDialog, change, **kw)
    w.edit_note(entries)
    return seen


def stored(w):
    with open(store_path(w.clips.video), encoding="utf-8") as f:
        return [c["note"] for c in json.load(f)["clips"]]


def ended(w):
    assert _wait(lambda: w.files_run is None)
    return w.status.currentMessage()


def counts(folder):
    """How many frames each video in a folder holds, hidden ones included."""
    return [len(everything(str(folder / n))) for n in sorted(os.listdir(folder)) if n.endswith(".mp4")]


def texts(w):
    return re.sub(r"\s+", " ", w.summary.text() + " | " + w.first.text() + " | " + w.problem.text())


# ------------------------------------------------------------------ notes
@pytest.mark.parametrize("value,note_", [("a cat", "a cat"), (None, ""), (5, ""), (["x"], ""), ({}, ""), (True, "")])
def test_a_stored_note(value, note_):
    e = ClipEntry(1.0, 2.0, note="x")
    d = {**e.to_dict(), "note": value}
    assert ClipEntry.from_dict(d).note == note_
    del d["note"]
    assert ClipEntry.from_dict(d).note == "" and ClipEntry.from_dict(e.to_dict()).note == "x"


def test_a_note_does_not_make_another_clip():
    a, b = ClipEntry(1.0, 2.0), ClipEntry(1.0, 2.0, note="x")
    assert a.same_clip(b) and not b.needs_reencode
    assert "note" in b.tags() and "note" not in a.tags()


def test_notes_from_the_menu(listed, monkeypatch):
    w = listed
    e = w.clips.entries
    e[1].status, e[1].out_path = DONE, "x.mp4"
    assert note(monkeypatch, w, [e[1]], "  A woman walks\nalong the beach. ") == [""]
    assert e[1].note == "A woman walks\nalong the beach." and stored(w) == ["", e[1].note, "", ""]
    assert (e[1].status, e[1].out_path) == (DONE, "x.mp4") and w.status.currentMessage() == "Note saved for the clip."
    row = w.clip_panel.tree.topLevelItem(1)
    assert "note" in row.text(4) and "Note: A woman walks along the beach." in row.toolTip(1)
    assert "note" not in w.clip_panel.tree.topLevelItem(0).text(4)
    assert note(monkeypatch, w, [e[1]], "x", accept=False) == [e[1].note] and "walks" in e[1].note
    # several: only what they share is filled in
    assert note(monkeypatch, w, [e[2], e[1]], "both") == [""] and stored(w) == ["", "both", "both", ""]
    assert w.status.currentMessage() == "Note saved for 2 clips."
    assert note(monkeypatch, w, [e[1], e[2]], "") == ["both"] and stored(w) == [""] * 4
    assert w.status.currentMessage() == "Note removed for 2 clips."
    note(monkeypatch, w, [e[0]], "y" * 1000)
    tip = w.clip_panel.tree.topLevelItem(0).toolTip(1)
    assert 200 < len(tip) < 500 and tip.rstrip().endswith("…")


def test_what_the_note_dialog_says():
    one, more, differ = NoteDialog("a", 1), NoteDialog("a", 3), NoteDialog("", 3, True)
    said = [d.findChild(appmod.QLabel, "note").text() for d in (one, more, differ)]
    assert "3 selected clips" in said[1] and "different notes" in said[2] and "selected" not in said[0]
    for key, mod, result in ((Qt.Key_Return, Qt.ControlModifier, QDialog.Accepted), (Qt.Key_Escape, Qt.NoModifier,
                                                                                    QDialog.Rejected)):
        d = NoteDialog("a")
        d.show()
        APP.processEvents()
        QTest.keyClick(d.edit, Qt.Key_Return)
        assert d.isVisible() and d.edit.toPlainText() == "a\n"
        QTest.keyClick(d.edit, key, mod)
        assert not d.isVisible() and d.result() == result and d.text() == "a"
    for d in (one, more, differ):
        d.deleteLater()


def test_a_note_while_the_list_is_exporting(listed, monkeypatch):
    w = listed
    e = w.clips.entries[0]
    e.status = RUNNING
    with monkeypatch.context() as m:
        m.setattr(type(w.batch), "running", property(lambda self: True))
        note(m, w, [e], "text")
    assert e.note == "text" and e.status == RUNNING and stored(w)[0] == "text"
    e.status = PENDING


def test_a_note_when_another_video_opens_behind_the_dialog(listed, video, monkeypatch):
    w = listed
    mine, e = w.clips, w.clips.entries[0]
    other = video("other", 2)
    note(monkeypatch, w, [e], "mine", during=lambda: _open(w, other))
    assert w.clips is not mine and e.note == "mine" and not w.clips.entries
    with open(store_path(mine.video), encoding="utf-8") as f:
        assert json.load(f)["clips"][0]["note"] == "mine"
    # a list that has been given up for another one isn't written over it
    _open(w, mine.video)
    monkeypatch.setattr(ClipList, "save", lambda self: pytest.fail("saved"))
    note(monkeypatch, w, [w.clips.entries[0]], "late", during=lambda: w._clip_lists.clear())


def test_a_clip_removed_behind_the_dialog(listed, monkeypatch):
    w = listed
    e = w.clips.entries[0]
    note(monkeypatch, w, [e], "x", during=lambda: w.clips.entries.remove(e))
    assert e.note == "" and len(w.clips.entries) == 3


def test_replacing_a_clip_keeps_its_note(listed, monkeypatch):
    w = listed
    note(monkeypatch, w, [w.clips.entries[0]], "stays")
    w.load_clip(w.clips.entries[0])
    w.flip_h()
    w.replace_clip(w.clips.entries[0])
    assert w.clips.entries[0].hflip and w.clips.entries[0].note == "stays" and stored(w)[0] == "stays"


# ------------------------------------------------------------------ menus
def test_the_lists_menu(listed, video, monkeypatch):
    w = listed
    w.show()
    APP.processEvents()
    asked = []
    for name in ("noteRequested", "datasetRequested", "soundRequested"):
        sig = getattr(w.clip_panel, name)
        sig.disconnect()
        sig.connect(lambda sel, name=name: asked.append((name, sel)))
    seen = {}
    for pick in ("Note…", "Export as dataset…", "Save sound as WAV"):
        seen = _menu(monkeypatch, w.clip_panel, 2, pick)
    assert asked == [(n, [w.clips.entries[2]]) for n in ("noteRequested", "datasetRequested", "soundRequested")]
    assert seen["Save sound as WAV"][0]
    _open(w, video("silent", 2, False))
    w.clips.entries.append(ClipEntry(0.0, 1.0))
    w._refresh_clips()
    APP.processEvents()
    assert _menu(monkeypatch, w.clip_panel, 0)["Save sound as WAV"] == (False, "This video has no sound")


def test_the_file_menu(window, video):  # noqa: F811
    w = window
    menu = next(a.menu() for a in w.menuBar().actions() if a.text().replace("&", "") == "File")
    texts_ = [a.text() for a in menu.actions() if a.text()]
    assert texts_.index("Export list as da&taset…") == texts_.index(next(t for t in texts_ if t.replace("&", "") ==
                                                                       "Export clip list")) + 1
    keys = [t[t.index("&") + 1].lower() for t in texts_ if "&" in t]
    assert len(keys) == len(set(keys))
    assert not w.a_sound.isEnabled() and w.a_sound.shortcut().isEmpty()
    _open(w, video())
    assert w.a_sound.isEnabled() and "output folder" in w.a_sound.toolTip()
    _open(w, video("silent", 2, False))
    assert not w.a_sound.isEnabled() and w.a_sound.toolTip() == "This video has no sound"
    w.close_video()
    assert not w.a_sound.isEnabled() and w.a_sound.toolTip() != "This video has no sound"


# ------------------------------------------------------------------ the dialog
def test_the_dataset_dialogs_summary(tmp_path):
    folder = tmp_path / "set"
    d = DatasetDialog(["walks", "", " runs\nfast"], str(folder), "woman", "", str(tmp_path))
    assert texts(d) == ("3 clips: woman_0001.mp4 to woman_0003.mp4 2 with a caption file, 1 without one (no text) | "
                        "First clip's caption: walks | ") and d.ok_btn.isEnabled()
    folder.mkdir()
    (folder / "Woman_0007.PNG").write_bytes(b"")
    d._look()
    d.trigger.setText(" ohwx ")
    assert texts(d) == ("3 clips: woman_0008.mp4 to woman_0010.mp4 With a caption file for each clip | "
                        "First clip's caption: ohwx, walks | ")
    assert d.choice() == (str(folder), "woman", "ohwx")
    d.prefix.setText("a:b")
    assert not d.ok_btn.isEnabled() and "characters" in d.problem.text() and "_0" not in d.summary.text()
    d.prefix.setText("man")
    assert d.ok_btn.isEnabled() and "man_0001.mp4 to man_0003.mp4" in d.summary.text()
    d.folder.setText("  ")
    assert _wait(lambda: not d.ok_btn.isEnabled()) and d.problem.text() == "Choose a folder."
    (tmp_path / "file").write_bytes(b"")
    d.folder.setText("file")                     # (counted from the output folder)
    d.accept()                                   # (Enter, before the folder has been looked into)
    assert d.result() != QDialog.Accepted and "not a folder" in d.problem.text()
    d.folder.setText("new")
    d.accept()
    assert d.result() == QDialog.Accepted and d.choice()[0] == str(tmp_path / "new")
    assert not (tmp_path / "new").exists()
    one = DatasetDialog([""], str(folder), "woman", "", str(tmp_path))
    assert texts(one) == ("1 clip: woman_0008.mp4 No caption files: there is no trigger text and no note | "
                          "First clip's caption: (none) | ") and one.ok_btn.isEnabled()
    long = DatasetDialog(["z" * 5000], str(folder), "woman", "", str(tmp_path))
    assert len(long.first.text()) < 400


# ------------------------------------------------------------------ the dataset run
def fill_in(**kw):
    def change(dlg):
        before = dlg.choice()
        for name, text in kw.items():
            getattr(dlg, name).setText(text)
        dlg._look()
        return before, texts(dlg)
    return change


def test_the_whole_list_as_a_dataset(listed, monkeypatch, out, boxes):  # noqa: F811
    w = listed
    e = w.clips.entries
    e[0].note, e[2].note, e[3].hflip = "walks", "runs", True
    e[1].status, e[1].out_path = DONE, "x.mp4"
    before = [x.to_dict() for x in e]
    defaults.settings().setValue("quick/lossless_when_possible", True)
    seen = answer(monkeypatch, DatasetDialog, fill_in())
    w.export_dataset()
    assert seen[0][0] == (str(out / "dataset"), "woman", "") and "woman_0001.mp4 to woman_0004.mp4" in seen[0][1]
    assert not w.b_quick.isEnabled() and w._exporting()
    e[2].note = "changed"                        # (what is written was taken at the start)
    said = ended(w)
    assert said == f"Dataset: 4 clips saved (woman_0001.mp4 to woman_0004.mp4): {out / 'dataset'}"
    assert w.b_quick.isEnabled() and not w._exporting() and not boxes
    assert sorted(os.listdir(out / "dataset")) == [
        "woman_0001.mp4", "woman_0001.txt", "woman_0002.mp4", "woman_0003.mp4", "woman_0003.txt", "woman_0004.mp4"]
    assert (out / "dataset" / "woman_0003.txt").read_bytes() == b"runs"
    # (three are copied; the mirrored one is encoded, at Quick export's 24 fps)
    assert counts(out / "dataset") == [30, 30, 30, 24]
    e[2].note = "runs"
    assert [x.to_dict() for x in e] == before and not w.a_last.isEnabled()
    defaults.settings().setValue("quick/lossless_when_possible", False)      # (as it is at first)
    # again, from the menu and with a trigger: the numbers go on, and what was typed is remembered
    seen = answer(monkeypatch, DatasetDialog, fill_in(trigger="ohwx", prefix="W"))
    w.export_dataset([e[2], e[0]])               # (in list order)
    ended(w)
    assert counts(out / "dataset") == [24, 24, 30, 30, 30, 24]               # (W_ comes before woman_)
    assert (out / "dataset" / "W_0001.txt").read_text() == "ohwx, walks"
    assert (out / "dataset" / "W_0002.txt").read_text() == "ohwx, runs"
    assert defaults.load_dataset() == (str(out / "dataset"), "W", "ohwx")
    seen = answer(monkeypatch, DatasetDialog, fill_in(), accept=False)
    w.export_dataset()
    assert seen[0][0] == (str(out / "dataset"), "W", "ohwx") and w.files_run is None


def test_what_stops_a_dataset_export(listed, monkeypatch, out, boxes):  # noqa: F811
    w = listed
    monkeypatch.setattr(DatasetDialog, "exec", lambda d: pytest.fail("asked"))
    for name, text in ((("_frames_blocked"), None), ("_keyframes_wanted", None), ("_source_changed", None)):
        with monkeypatch.context() as m:
            m.setattr(w, name, lambda *a: True)
            w.export_dataset()
    keys, w.info.keyframes = w.info.keyframes, []

    class Probe:
        token = w._video_token

        def isRunning(self):
            return True
    w._probe_threads, threads = [Probe()], w._probe_threads
    w.export_dataset()
    assert "still being read" in w.status.currentMessage()
    w.info.keyframes, w._probe_threads = keys, threads
    w.clips.entries.clear()
    w.export_dataset()
    assert "clip list is empty" in w.status.currentMessage()
    w.close_video()
    w.export_dataset()
    assert "clip list is empty" in w.status.currentMessage() and w.files_run is None and not boxes


def test_a_video_replaced_behind_the_dialog(listed, monkeypatch, out, boxes):  # noqa: F811
    stamps = iter([(1, 1), (2, 2)])
    monkeypatch.setattr(appmod, "_file_stamp", lambda path: next(stamps))
    answer(monkeypatch, DatasetDialog, fill_in())
    listed.export_dataset()
    assert listed.files_run is None and "while the window was open" in str(boxes) and not os.listdir(out)


def test_a_folder_that_cannot_be_made(listed, monkeypatch, out, boxes):  # noqa: F811
    monkeypatch.setattr(appmod.os, "makedirs", lambda *a, **k: (_ for _ in ()).throw(PermissionError(13, "No access")))
    answer(monkeypatch, DatasetDialog, fill_in())
    listed.export_dataset()
    assert listed.files_run is None and boxes[0][0] == "critical" and "No access" in boxes[0][1][2]


def test_one_export_at_a_time_and_cancel(listed, monkeypatch, out, boxes):  # noqa: F811
    w = listed
    answer(monkeypatch, DatasetDialog, fill_in())
    monkeypatch.setattr(dataset, "copies", lambda *a: False)
    w.clips.entries += [ClipEntry(e.start, e.end) for e in w.clips.entries * 5]     # (it lasts a while)
    w.export_dataset()
    run = w.files_run
    assert _wait(lambda: run.names) and w.qx_label.text().startswith("Writing dataset, clip ")
    for start in (w.export_dataset, w.save_sound, w.quick_export, w.export_list, w.save_all_frames):
        w.status.clearMessage()
        start()
        assert w.files_run is run and w.quick_job is None and w.frames_run is None and not w.batch.running
    w._quick_cancel()
    said = ended(w)
    n = len(run.names)
    assert said == f"Dataset export cancelled ({n} clip{'s' if n != 1 else ''} saved before that)."
    assert sorted(os.listdir(out / "dataset")) == sorted(run.names) and n < 24
    assert not [b for b in boxes if b[0] == "critical"]


def test_another_video_can_be_opened_meanwhile(listed, video, monkeypatch, out):
    w = listed
    answer(monkeypatch, DatasetDialog, fill_in())
    w.export_dataset()
    _open(w, video("other", 2))
    w.close_video()
    assert ended(w).startswith("Dataset: 4 clips saved")
    assert counts(out / "dataset") == [24] * 4


def test_closing_the_window_stops_it(listed, monkeypatch, out):
    w = listed
    answer(monkeypatch, DatasetDialog, fill_in())
    monkeypatch.setattr(dataset, "copies", lambda *a: False)
    w.export_dataset()
    run = w.files_run
    monkeypatch.setattr(appmod.QMessageBox, "question", staticmethod(lambda *a, **k: appmod.QMessageBox.Yes))  # "Quit and stop?"
    w.close()
    assert not run.running and not [n for n in os.listdir(out / "dataset") if n.endswith(".partial")]


def test_failures_and_warnings_are_told(listed, monkeypatch, out, boxes):  # noqa: F811
    w = listed
    w.clips.entries[3].out_fps, w.clips.entries[3].out_frames = "24", 48     # (it runs past the video's end)
    w.clips.entries[3].end = 5.0
    real = dataset._write_caption
    monkeypatch.setattr(dataset, "_write_caption", lambda path, text: real(path, text) if "one" not in text else
                        (_ for _ in ()).throw(OSError("the disk is full")))
    w.clips.entries[0].note = "one"
    answer(monkeypatch, DatasetDialog, fill_in())
    w.export_dataset()
    said = ended(w)
    assert said.startswith("Dataset: 3 clips saved (woman_0001.mp4 to woman_0003.mp4), 1 failed: ")
    assert "1 to check: woman_0003.mp4: The clip has " in said and "instead of 48" in said
    kind, (_, title, text) = boxes[0]
    assert (kind, title) == ("critical", "Export as dataset")
    assert text == "1 clip could not be written. The first one:\n\nthe disk is full"


# ------------------------------------------------------------------ sound
def length(path):
    with wave.open(str(path)) as f:
        return f.getnframes() / f.getframerate()


def test_the_selections_sound(listed, monkeypatch, out, boxes):  # noqa: F811
    w = listed
    w.clear_marks()
    w.save_sound()
    assert boxes and boxes[0][0] == "information" and w.files_run is None and not os.listdir(out)
    w.load_clip(w.clips.entries[1])
    w.save_sound()
    said, name = ended(w), "woman_clip_1_00-2_00.wav"
    assert os.listdir(out) == [name] and length(out / name) == 1.0 and said == f"Saved sound: {out / name}"
    assert not w.a_last.isEnabled() and all(e.status == PENDING for e in w.clips.entries)


def test_the_sound_of_listed_clips(listed, monkeypatch, out, boxes):  # noqa: F811
    w = listed
    monkeypatch.setattr(sound, "H3_SECONDS", sound.Fraction(1, 2))
    w.save_entry_sound(w.clips.entries[2:] + w.clips.entries[:1])
    said = ended(w)
    limit = "MiniMax H3 training uses only the first 15.083 s of a sound file."
    assert said == f"Sound of 3 clips saved: {out}  3 are longer than 15.083 s: {limit}"
    assert len(os.listdir(out)) == 3 and not boxes
    w.save_entry_sound(w.clips.entries[:1])
    assert ended(w).endswith(f"woman_clip_0_00-1_00_1.wav  {limit}")


def test_a_silent_stretch_and_a_failure_are_told(listed, monkeypatch, out, boxes):  # noqa: F811
    w, real = listed, sound.write_sound
    monkeypatch.setattr(sound, "write_sound", lambda *a: real(*a) and False)
    w.save_entry_sound(w.clips.entries[:1])
    assert ended(w).endswith("  The video has no sound there, so the file is silent.")
    w.save_entry_sound(w.clips.entries[:2])
    assert ended(w).endswith("  2 without any sound there (silent files).")
    monkeypatch.setattr(sound, "write_sound", lambda *a: (_ for _ in ()).throw(ValueError("no")))
    w.save_entry_sound(w.clips.entries[:2])
    assert ended(w) == f"Sound of 0 clips saved, 2 failed: {out}"
    assert boxes[-1][1][1:] == ("Save sound as WAV", "2 clips could not be written. The first one:\n\n"
                                                     "The sound could not be saved: no")


def test_a_video_without_sound(window, video, out, boxes):  # noqa: F811
    _open(window, video("silent", 2, False))
    window.clips.entries.append(ClipEntry(0.0, 1.0))
    window.save_entry_sound(window.clips.entries)
    assert window.status.currentMessage() == "This video has no sound." and window.files_run is None
