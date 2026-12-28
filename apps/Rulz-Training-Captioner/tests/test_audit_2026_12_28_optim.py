"""The optimization audit of 2026-12-28: what is remembered instead of being worked out again. These count the work
and compare the answers with the long way; no times, so a slow machine can't fail them."""
import os
import random

import pytest
from PySide6.QtWidgets import QApplication

from captioner import main_window, model, video
from captioner.model import BUSY, ERROR, IDLE, QUEUED, ImageModel, load_entries
from test_video import FakeFfmpeg


def _entries(folder, n):
    return [{"path": str(folder / f"{i}.png"), "caption": "", "has_file": False, "status": IDLE} for i in range(n)]


# ------------------------------------------------------------------ the number of failed images
class _Watched(list):
    """The model's images, noting each time something goes through all of them."""
    walks = 0

    def __iter__(self):
        self.walks += 1
        return super().__iter__()


def test_the_new_looks_failed_chip_does_not_go_through_the_list(win, tmp_path):
    win.switch_look(True)
    try:
        win.model.add_entries(_entries(tmp_path, 50))
        win.model.set_status(str(tmp_path / "3.png"), ERROR)
        win.model.set_statuses([5, 6], ERROR)
        QApplication.processEvents()
        win.model.items = watched = _Watched(win.model.items)
        win.frame.stats_changed()
        assert win.frame.chip["failed"][0].text() == "Failed  3"
        assert watched.walks == 0
    finally:
        win.switch_look(False)


def test_the_number_of_failed_images_is_right_after_every_kind_of_change(tmp_path, monkeypatch):
    m = ImageModel()
    broken, write = [], model.write_caption

    def write_caption(path, text):
        if broken:
            raise PermissionError(13, "locked", path)
        write(path, text)
    monkeypatch.setattr(model, "write_caption", write_caption)

    def right():
        assert m.failed_count() == sum(it["status"] == ERROR for it in m.items)
    # a caption file that is there but can't be read: that image is listed as failed
    (tmp_path / "locked.txt").mkdir()
    m.add_entries(load_entries([str(tmp_path / "locked.png"), str(tmp_path / "fine.png")]))
    assert m.failed_count() == 1
    m.add_entries(_entries(tmp_path, 30))
    rnd = random.Random(1)
    for step in range(300):
        rows = rnd.sample(range(len(m.items)), 3)
        what = step % 8
        if what == 0:
            m.set_status(m.items[rows[0]]["path"], ERROR)
        elif what == 1:
            m.set_statuses(rows, rnd.choice([QUEUED, BUSY, ERROR]))
        elif what == 2:
            m.set_statuses(range(len(m.items)), IDLE, only=(QUEUED, BUSY))
        elif what == 3 or what == 4:  # a save, or one that fails
            broken[:] = [1] if what == 4 else []
            try:
                m.set_caption(rows[0], f"caption {step}")
            except RuntimeError:
                pass
            broken.clear()
        elif what == 5:
            m.show_caption(rows[1], "from the disk")
        elif what == 6:
            m.undo()
        elif len(m.items) > 10:
            m.remove_rows(rows[:1])
        right()
    assert m.failed_count() > 0
    m.clear()
    assert m.failed_count() == 0
    m.add_entries(_entries(tmp_path, 3))
    assert m.failed_count() == 0


# ------------------------------------------------------------------ File > Send folder to RulZ AI Trainer
def test_the_menu_looks_at_one_image_of_each_folder(win, tmp_path, monkeypatch):
    folders = [tmp_path / "set", tmp_path / "set" / "a", tmp_path / "set" / "b" / "c"]
    for f in folders:
        win.model.add_entries(_entries(f, 40))
    monkeypatch.setattr(main_window.rulz_sendto, "path_problem", lambda kind, path: "")  # (it knows Windows paths only)
    asked, real = [], os.path.abspath
    monkeypatch.setattr(os.path, "abspath", lambda p: asked.append(os.fspath(p)) or real(p))
    assert win._send_folder() == (str(tmp_path / "set"), "")
    assert sum(p.endswith(".png") for p in asked) == len(folders)


# ------------------------------------------------------------------ clips
@pytest.fixture
def clip(tmp_path):
    video.restart()  # (a window that an earlier test closed stopped it)
    p = tmp_path / "clip.mp4"
    p.write_bytes(b"a clip")
    return str(p)


def _probes(ff):
    return sum(args[0] == "ffprobe" for args in ff.runs)


def test_a_clip_is_probed_once_for_its_thumbnail_preview_and_caption(monkeypatch, clip):
    ff = FakeFfmpeg(monkeypatch, frames=(b"a", b"b", b"c", b"d"))
    video.middle_frame(clip, 256)
    video.extract_frames(clip, 4, 1024, tag="preview")
    video.frames_b64(clip, 4, 1024)
    assert _probes(ff) == 1
    assert ff.seeks()[1:5] == ff.seeks()[5:9] == [0.25, 0.75, 1.25, 1.75]


def test_a_clip_that_was_written_again_is_probed_again(monkeypatch, clip):
    FakeFfmpeg(monkeypatch, frames=(b"a",))
    video.extract_frames(clip, 1, 256)
    with open(clip, "ab") as f:
        f.write(b", now longer")
    ff = FakeFfmpeg(monkeypatch, probe_json=b'{"streams":[{"duration":"8.0"}]}', frames=(b"a",))
    video.extract_frames(clip, 1, 256)
    assert _probes(ff) == 1 and ff.seeks() == [4.0]
    os.utime(clip, ns=(10 ** 18, 10 ** 18))  # the same size, another date
    video.extract_frames(clip, 1, 256)
    assert _probes(ff) == 2


def test_a_probe_that_failed_is_not_remembered_and_the_store_is_bounded(monkeypatch, tmp_path):
    video.restart()
    monkeypatch.setattr(video, "PROBES_KEPT", 3)
    monkeypatch.setattr(video, "_probed", type(video._probed)())
    clips = []
    for i in range(6):
        clips.append(tmp_path / f"{i}.mp4")
        clips[-1].write_bytes(b"x")
    ff = FakeFfmpeg(monkeypatch, probe_json=b"no json", frames=(b"a",))
    for _ in range(2):
        with pytest.raises(RuntimeError):
            video.extract_frames(str(clips[0]), 1, 256)
    assert _probes(ff) == 2 and not video._probed
    FakeFfmpeg(monkeypatch, frames=(b"a",))
    for c in clips:
        video.extract_frames(str(c), 1, 256)
    assert [os.path.basename(k[0]) for k in video._probed] == ["3.mp4", "4.mp4", "5.mp4"]
