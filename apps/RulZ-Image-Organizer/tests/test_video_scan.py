"""Videos in a scan (2.0.0): which files become videos, reading them for faces, and going on where a stopped or crashed
RulZ was. The result must be the one an undisturbed scan gives."""
import os
import sqlite3
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import test_video as kit
from rulz import config, imaging, scanner, video
from rulz.db import Database
from rulz.faces import DetectedFace, FaceAttrs

WHO = {"red": kit.vec(1), "green": kit.vec(0, 1), "blue": kit.vec(0, 0, 1)}


class FakeEngine:
    """Finds the people of ``kit.picture``: a face in each block of colour, in this person's likeness. How sure it is
    depends on how light the frame is, so that one frame is better than another."""
    body = None

    def detect(self, bgr):
        out = []
        H, W = bgr.shape[:2]
        for side in (0, 1):
            b, g, r = bgr[H // 2, W // 4 + side * W // 2].astype(float)
            light = max(b, g, r)
            who = next((n for n, v in (("red", r), ("green", g), ("blue", b)) if v == light and v > 1.8 * min(b, g, r)),
                       None)
            if who:
                out.append(DetectedFace((0.1 + side / 2, 0.2, 0.3, 0.5), 0.5 + light / 600, WHO[who],
                                        FaceAttrs("happy", 0.9, 0.1, 0.5, 0.0, "standing", False)))
        return out


def flickering(path, scenes):
    """``kit.make_video`` with frames of different light."""
    w = kit.cv2.VideoWriter(str(path), kit.cv2.CAP_FFMPEG, kit.cv2.VideoWriter_fourcc(*"mp4v"), kit.FPS, (320, 240))
    n = 0
    for seconds, *people in scenes:
        for _ in range(seconds * kit.FPS):
            w.write((kit.picture(*people) * (0.7 + 0.3 * (n * 7 % 11) / 10)).astype(np.uint8))
            n += 1
    w.release()
    return str(path)


def never():
    return False


def scan(db, engine=FakeEngine, should_stop=never, progress=lambda *a: None, **kw):
    return scanner.full_scan(db, engine, progress, lambda: None, should_stop, **kw)


def sync(db):
    return scanner.sync_files(db, lambda *a: None, never)


def names(db, where="1"):
    return sorted(os.path.basename(r[0]) for r in db.q(f"SELECT path FROM photos WHERE {where}"))


def row(db, name):
    return next(r for r in db.q("SELECT * FROM photos") if os.path.basename(r["path"]) == name)


def photo(path, shade=90, size=(64, 48)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (shade, 90, 160)).save(path)
    return path


def appearances(db, name):
    """Everything that is stored of a video's faces, the crops included, but for the ids."""
    pid = row(db, name)["id"]
    cols = [r[1] for r in db.q("PRAGMA table_info(faces)")
            if r[1] not in ("id", "photo_id", "person_id", "assigned_by")]
    return [(*tuple(r)[1:], config.face_crop_path(r[0]).read_bytes())
            for r in db.q(f"SELECT id, {', '.join(cols)} FROM faces WHERE photo_id=? ORDER BY from_ms, x", (pid,))]


def state(db):
    return [tuple(r) for r in db.q("SELECT photo_id, pos_ms, tries, tried_pos FROM video_state")]


@pytest.fixture
def lib(db, tmp_path):
    folder = tmp_path / "pics"
    folder.mkdir()
    db.add_folder(str(folder))
    return folder


@pytest.fixture
def save_always(monkeypatch):
    """A point to go on from after every frame, whatever the clock says."""
    monkeypatch.setattr(scanner, "VIDEO_SAVE_EVERY", 0)


LONG = [(14, "red"), (6, "red", "green"), (13, "", ""), (9, "red", "blue"), (4, "", "green"), (16, "green", "")]


# ---- which files ---------------------------------------------------------------------------------------------------
def test_a_scan_stores_photos_and_videos(db, lib):
    photo(lib / "a.jpg")
    kit.make_video(lib / "b.mp4", [(6, "red"), (12, ""), (4, "red", "green")])
    said, fresh = [], []
    msg = scan(db, progress=lambda a, b, text: said.append(text), rewritten=lambda p, f: fresh.append((p, f)))
    v = row(db, "b.mp4")
    assert (v["kind"], v["duration_ms"], v["width"], v["height"], v["faces_done"], v["meta_done"], v["error"]) == \
        (1, 22_000, 320, 240, 1, 1, None)
    assert v["taken_at"] == v["mtime"] and v["phash"] is None
    assert Image.open(config.thumb_path(v["id"])).size == (320, 240)
    got = [(f.from_ms, f.to_ms, f.frame_ms) for f in db.faces_in_photo(v["id"])]
    assert got == [(0, 4000, 0), (18_000, 20_000, 18_000), (18_000, 20_000, 18_000)]
    p = db.photo(v["id"])
    assert p.is_video and p.duration_ms == 22_000
    a = row(db, "a.jpg")
    assert (a["kind"], a["duration_ms"], a["faces_done"]) == (0, None, 1) and not db.photo(a["id"]).is_video
    assert all(f.from_ms is None for f in db.faces_in_photo(a["id"]))
    assert msg.startswith("Analyzed 1 photos and 1 video. 1 photos · 1 video · ")
    assert "Looking for people in videos… 1 of 1 · b.mp4 · 0:20 of 0:22" in said
    assert ([v["id"]], []) in fresh and any(not p and len(f) == 3 for p, f in fresh)
    assert state(db) == []
    assert scan(db) == "1 photos · 1 video · 0 people"  # nothing left to do


def test_the_shortest_video_is_read_first(db, lib):
    for name, seconds in (("a.mp4", 8), ("b.mp4", 2), ("c.mp4", 4)):
        kit.make_video(lib / name, [(seconds, "red")])
    said = []
    scan(db, progress=lambda a, b, text: said.append(text))
    order = [t.split(" · ")[1] for t in said if t.startswith("Looking for people") and t.endswith("0:00 of " + t[-4:])]
    assert order == ["b.mp4", "c.mp4", "a.mp4"]


def clip(path, ms=2800, size=1000):
    """A clip that says how long it is (nothing else in it is ever read for a Live Photo)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(kit.mov(kit.mvhd(duration=ms)) + bytes(size))
    return path


def test_live_photo_clips_are_left_out_and_not_read_again(db, lib, monkeypatch):
    photo(lib / "IMG_1.jpg")
    clip(lib / "img_1.MOV")                       # the Live Photo's
    photo(lib / "IMG_2.jpg")
    clip(lib / "IMG_2.mov", ms=5001)              # too long: a video with a still beside it
    clip(lib / "IMG_3.mov")                       # no photo of that name
    photo(lib / "other" / "IMG_3.jpg")            # ... in this folder
    photo(lib / "IMG_4.jpg")
    (lib / "IMG_4.mov").write_bytes(b"?" * 900)   # doesn't say how long
    photo(lib / "IMG_5.jpg")
    clip(lib / "IMG_5.mp4")                       # not what an iPhone writes
    read = []
    real = video.read_mp4
    monkeypatch.setattr(video, "read_mp4", lambda p: read.append(os.path.basename(p)) or real(p))
    sync(db)
    assert names(db, "kind=1") == ["IMG_2.mov", "IMG_3.mov", "IMG_4.mov", "IMG_5.mp4"]
    assert "img_1.MOV" in read
    # the lengths are known now, also of the one that doesn't say (from the decoder: that doesn't count)
    db.x("UPDATE photos SET duration_ms=CASE WHEN path LIKE '%IMG_4%' THEN 2800 ELSE 5001 END")
    read.clear()
    sync(db)
    assert read == ["IMG_4.mov"] and "IMG_4.mov" in names(db)
    db.x("UPDATE photos SET duration_ms=9000 WHERE path LIKE '%IMG_4%'")
    read.clear()
    sync(db)
    assert read == []
    # it changed: looked at again. The photo is gone: now it is a video
    clip(lib / "img_1.MOV", ms=2900, size=2000)
    sync(db)
    assert read == ["img_1.MOV"] and "img_1.MOV" not in names(db)
    (lib / "IMG_1.jpg").unlink()
    sync(db)
    assert "img_1.MOV" in names(db, "kind=1") and not db.q("SELECT * FROM live_clips")


def test_a_big_live_clip_is_a_video(db, lib, monkeypatch):
    monkeypatch.setattr(scanner, "LIVE_CLIP_BYTES", 5000)
    photo(lib / "a.jpg")
    clip(lib / "a.mov", size=5000)
    sync(db)
    assert names(db, "kind=1") == ["a.mov"]


def test_a_clip_the_user_used_stays_also_under_a_new_name(db, lib):
    for n in "ab":
        clip(lib / "x" / f"{n}.mov", size=1000 if n == "a" else 2000)
    sync(db)
    db.x("UPDATE photos SET duration_ms=2800, meta_done=1")
    ids = {n: row(db, n)["id"] for n in ("a.mov", "b.mov")}
    db.set_favorite([ids["a.mov"]])
    for n in "ab":  # now the photos they belong to are added
        photo(lib / "x" / f"{n}.jpg", shade=50 if n == "a" else 99)
    sync(db)
    assert names(db, "kind=1") == ["a.mov"]
    os.rename(lib / "x", lib / "y")
    sync(db)
    assert row(db, "a.mov")["id"] == ids["a.mov"] and row(db, "a.mov")["favorite"] == 1
    assert names(db, "kind=1") == ["a.mov"]


def test_typescript_is_not_listed(db, lib):
    (lib / "index.mts").write_text("export const x = 1;\n" * 30)
    (lib / "index.ts").write_text("export const x = 1;\n" * 30)
    sync(db)
    assert names(db) == []


def test_a_moved_video_keeps_its_row(db, lib):
    kit.make_video(lib / "a.mp4", [(4, "red")])
    scan(db)
    before = row(db, "a.mp4")
    (lib / "sub").mkdir()
    os.rename(lib / "a.mp4", lib / "sub" / "b.mp4")
    assert sync(db) == 0
    after = row(db, "b.mp4")
    assert (after["id"], after["kind"], after["duration_ms"], after["faces_done"]) == \
        (before["id"], 1, before["duration_ms"], 1)


def test_a_photo_with_a_videos_name_is_something_new(db, lib):
    photo(lib / "a.jpg")
    kit.make_video(lib / "b.mp4", [(4, "red")])
    scan(db)
    old = {row(db, n)["id"] for n in ("a.jpg", "b.mp4")}
    os.rename(lib / "a.jpg", lib / "a.mp4")
    os.rename(lib / "b.mp4", lib / "b.jpg")
    scan(db)
    a, b = row(db, "a.mp4"), row(db, "b.jpg")
    assert not {a["id"], b["id"]} & old
    assert (a["kind"], b["kind"]) == (1, 0) and b["error"]
    assert b["duration_ms"] is None and not db.faces_in_photo(b["id"])


def test_a_file_that_is_no_video_says_so_until_it_changes(db, lib):
    (lib / "a.mp4").write_bytes(b"nothing" * 100)
    scan(db)
    r = row(db, "a.mp4")
    assert "isn't a video" in r["error"] and r["faces_done"] == 1 and state(db) == []
    assert db.stats()["pending"] == 0 and db.stats()["videos_pending"] == 0
    kit.make_video(lib / "a.mp4", [(4, "red")])
    scan(db)
    r = row(db, "a.mp4")
    assert r["error"] is None and r["duration_ms"] == 4000 and len(db.faces_in_photo(r["id"])) == 1


def test_a_date_and_place_from_the_file(db, lib, monkeypatch):
    kit.make_video(lib / "a.mp4", [(4, "red")])
    monkeypatch.setattr(video, "read_mp4", lambda p: video.Mp4Info(4000, 1.5e9, (48.8577, 2.295)))
    scan(db)
    r = row(db, "a.mp4")
    assert (r["taken_at"], r["lat"], r["lon"]) == (1.5e9, 48.8577, 2.295)


def test_long_and_foreign_names(db, lib):
    folder = lib / "ünïcødé 日本" / ("long " * 20).strip() / ("name " * 20).strip()
    kit.make_video(folder / "größe.mp4", [(4, "red")])
    scan(db)
    r = row(db, "größe.mp4")
    assert len(r["path"]) > 260 and r["error"] is None and len(db.faces_in_photo(r["id"])) == 1


# ---- the switch ----------------------------------------------------------------------------------------------------
def test_with_the_switch_off_videos_are_listed_but_not_searched(db, lib):
    kit.make_video(lib / "a.mp4", [(4, "red")])
    assert db.video_faces_on()
    db.set_video_faces(False)
    assert scan(db) == "0 photos · 1 video · 0 people"
    r = row(db, "a.mp4")
    assert (r["meta_done"], r["faces_done"], r["duration_ms"]) == (1, 0, 4000) and config.thumb_path(r["id"]).exists()
    s = db.stats()
    assert (s["photos"], s["videos"], s["pending"], s["videos_pending"]) == (1, 1, 0, 1)
    db.set_video_faces(True)
    assert db.stats()["pending"] == 1
    scan(db)
    assert len(db.faces_in_photo(r["id"])) == 1 and db.stats()["videos_pending"] == 0


def test_switched_off_while_a_video_is_read(db, lib, save_always):
    flickering(lib / "a.mp4", LONG)
    sync(db)
    scanner.list_videos(db, lambda *a: None, lambda: None, never)
    seen = []

    def progress(_a, _b, text):
        seen.append(text)
        if len(seen) == 12:
            db.set_video_faces(False)

    assert scanner.process_videos(db, progress, lambda: None, never, FakeEngine) == 0  # no error: just done for now
    (_, pos, tries, tried), = state(db)
    assert pos and tries == 0 and tried is None and len(seen) == 12


# ---- stopping and going on -----------------------------------------------------------------------------------------
@pytest.fixture
def undisturbed(data_dir, tmp_path, monkeypatch):
    """(the video, what a scan that nobody stops stores of it)."""
    source = tmp_path / "source"
    source.mkdir()
    path = flickering(source / "v.mp4", LONG)
    monkeypatch.setenv("RULZ_DATA_DIR", str(tmp_path / "data0"))
    other = Database()
    other.add_folder(str(source))
    scan(other)
    result = appearances(other, "v.mp4")
    other.close()
    monkeypatch.setenv("RULZ_DATA_DIR", str(data_dir))
    assert len(result) >= 5 and len({r[-1] for r in result}) > 1
    return path, result


def put(lib, path):
    os.link(path, lib / "v.mp4")


def read_until(db, stop_after_frames=None, stop_after_looks=None) -> bool:
    """Read the videos; stop after so many frames were sent to the detector, or after ``should_stop`` was asked that
    often. True when it was stopped."""
    frames, looks = [], []

    def should_stop():
        looks.append(1)
        return len(frames) == stop_after_frames or (stop_after_looks is not None and len(looks) > stop_after_looks)

    try:
        scanner.process_videos(db, lambda *a: frames.append(1), lambda: None, should_stop, FakeEngine)
    except scanner.Cancelled:
        assert all(s[2:] == (0, None) for s in state(db))  # an attempt that ended is no crash
        assert not db.q("SELECT 1 FROM faces")             # nothing half-done is shown
        return True
    return False


def test_stopped_again_and_again_gives_the_same_faces(db, lib, undisturbed, save_always):
    put(lib, undisturbed[0])
    sync(db)
    scanner.list_videos(db, lambda *a: None, lambda: None, never)
    positions = []
    while read_until(db, stop_after_frames=12):  # (at most 8 are in the works: each time it gets at least 4 further)
        positions.append(state(db)[0][1])
    assert len(positions) >= 2 and positions == sorted(set(positions))
    assert appearances(db, "v.mp4") == undisturbed[1]
    assert state(db) == []


@pytest.mark.parametrize("looks", [0, 1, 2, 3, 30, 77, 120])
def test_stopped_at_any_moment_gives_the_same_faces(db, lib, undisturbed, looks):
    put(lib, undisturbed[0])
    sync(db)
    scanner.list_videos(db, lambda *a: None, lambda: None, never)
    assert read_until(db, stop_after_looks=looks)
    assert not read_until(db)
    assert appearances(db, "v.mp4") == undisturbed[1] and state(db) == []


def test_going_on_after_every_single_frame(db, lib, undisturbed, monkeypatch):
    """Each position there is, saved and gone on from, without the clock or the pool deciding which."""
    monkeypatch.setattr(scanner, "_local", threading.local())  # another test's engine can be left on this thread
    put(lib, undisturbed[0])
    sync(db)
    scanner.list_videos(db, lambda *a: None, lambda: None, never)
    path = str(lib / "v.mp4")
    tracker, pos = video.Tracker(db.match_threshold()), None
    while True:
        following = next(iter(video.sample(path, after_ms=pos)), None)
        if following is None:
            break
        pos, bgr = following
        tracker.add(pos, scanner._video_faces(pos, bgr, FakeEngine))
        tracker = video.Tracker.load(tracker.dump())
    with db.transaction():
        scanner._replace_appearances(db, row(db, "v.mp4")["id"], tracker.finish())
    assert appearances(db, "v.mp4") == undisturbed[1]


def test_a_video_is_read_on_also_when_the_library_is_locked_meanwhile(data_dir, lib, undisturbed, save_always, db):
    put(lib, undisturbed[0])
    scan_db = Database(timeout=0)
    sync(scan_db)
    scanner.list_videos(scan_db, lambda *a: None, lambda: None, never)
    other = sqlite3.connect(str(db.path), isolation_level=None, check_same_thread=False)
    seen = []

    def progress(*_a):  # on the scan's own thread: between the 5th and the 15th frame nothing can be saved
        seen.append(1)
        if len(seen) == 5:
            other.execute("BEGIN IMMEDIATE")
        if len(seen) == 15:
            other.execute("COMMIT")

    assert scanner.process_videos(scan_db, progress, lambda: None, never, FakeEngine) == 1
    other.close()
    assert appearances(scan_db, "v.mp4") == undisturbed[1]
    scan_db.close()


def test_a_short_hiccup_of_the_drive_loses_nothing(db, lib, undisturbed, monkeypatch):
    put(lib, undisturbed[0])
    sync(db)
    scanner.list_videos(db, lambda *a: None, lambda: None, never)
    real, opened = video.open_capture, []

    class Cut:
        def __init__(self, cap):
            self.cap, self.n = cap, 0

        def __getattr__(self, name):
            return getattr(self.cap, name)

        def grab(self):
            self.n += 1
            return self.n < 50 and self.cap.grab()

    def open_capture(path):
        opened.append(path)
        return Cut(real(path)) if len(opened) == 1 else real(path)

    monkeypatch.setattr(video, "open_capture", open_capture)
    scanner.process_videos(db, lambda *a: None, lambda: None, never, FakeEngine)
    assert len(opened) == 2
    assert appearances(db, "v.mp4") == undisturbed[1]


def test_a_video_that_ends_early_is_read_as_far_as_it_goes(db, lib, monkeypatch):
    path = flickering(lib / "v.mp4", LONG)
    sync(db)
    scanner.list_videos(db, lambda *a: None, lambda: None, never)
    db.x("UPDATE photos SET duration_ms=600000")  # what a damaged file can claim
    assert scanner.process_videos(db, lambda *a: None, lambda: None, never, FakeEngine) == 1
    assert row(db, os.path.basename(path))["faces_done"] == 1


def test_a_drive_that_goes_away_leaves_the_video_for_later(db, lib, monkeypatch, undisturbed, save_always):
    put(lib, undisturbed[0])
    sync(db)
    scanner.list_videos(db, lambda *a: None, lambda: None, never)
    real, away = scanner._as_known, []

    def progress(*_a):
        away.append(1)

    monkeypatch.setattr(scanner, "_as_known", lambda r: None if len(away) > 9 else real(r))
    assert scanner.process_videos(db, progress, lambda: None, never, FakeEngine) == 0
    r = row(db, "v.mp4")
    assert r["faces_done"] == 0 and r["error"] is None and state(db)[0][2:] == (0, None)
    monkeypatch.setattr(scanner, "_as_known", real)
    scan(db)
    assert appearances(db, "v.mp4") == undisturbed[1]


def test_a_folder_that_is_away_is_not_an_error(db, lib):
    kit.make_video(lib / "a.mp4", [(4, "red")])
    sync(db)
    os.rename(lib, str(lib) + "-away")
    msg = scan(db)
    assert "1 video couldn't be opened and will be tried again on the next scan" in msg
    assert row(db, "a.mp4")["error"] is None and state(db) == []
    os.rename(str(lib) + "-away", lib)
    scan(db)
    assert len(db.faces_in_photo(row(db, "a.mp4")["id"])) == 1


def test_a_file_replaced_while_it_is_read_is_not_stored(db, lib, save_always):
    """What was found belongs to neither file."""
    path = flickering(lib / "a.mp4", LONG)
    sync(db)
    scanner.list_videos(db, lambda *a: None, lambda: None, never)
    n = []

    def progress(*_a):
        n.append(1)
        if len(n) == 8:
            st = os.stat(path)
            os.utime(path, (st.st_atime, st.st_mtime + 100))

    assert scanner.process_videos(db, progress, lambda: None, never, FakeEngine) == 0
    r = row(db, "a.mp4")
    assert r["faces_done"] == 0 and not db.faces_in_photo(r["id"])
    path = kit.make_video(lib / "a.mp4", [(6, "", "blue")])
    scan(db)
    f, = db.faces_in_photo(r["id"])
    assert (f.from_ms, f.to_ms) == (0, 4000) and row(db, "a.mp4")["duration_ms"] == 6000 and state(db) == []


def test_unknown_length(db, lib, monkeypatch):
    kit.make_video(lib / "a.mp4", [(7, "red")])
    real = video.look

    def look(*a):
        about, shown = real(*a)
        about.duration_ms = None
        return about, shown

    monkeypatch.setattr(video, "look", look)
    said = []
    scan(db, progress=lambda a, b, text: said.append(text))
    assert "Looking for people in videos… 1 of 1 · a.mp4 · 0:06" in said
    assert row(db, "a.mp4")["duration_ms"] == 6500  # the last frame's time: all there is to know


def test_uneven_frame_times(db, lib, monkeypatch):
    """The times that are stored are the ones the frames have."""
    (lib / "a.mkv").write_bytes(bytes(9))
    sync(db)
    db.x("UPDATE photos SET meta_done=1, duration_ms=75000")
    monkeypatch.setattr(video, "open_capture", lambda p: kit.FakeCapture(kit.UNEVEN, late=3000))

    class Engine(FakeEngine):
        def detect(self, bgr):
            return [DetectedFace((0, 0, 1, 1), 0.9, WHO["red"], FaceAttrs())]

    monkeypatch.setattr(config, "MIN_VIDEO_FACE_PX", 10)
    scanner.process_videos(db, lambda *a: None, lambda: None, never, Engine)
    got = [(r[0], r[1]) for r in db.q("SELECT from_ms, to_ms FROM faces ORDER BY from_ms")]
    assert got == [(0, 41_000), (55_000, 58_200), (71_000, 75_000)]


def test_small_faces_are_left_out(db, lib):
    class Engine(FakeEngine):
        def detect(self, bgr):
            H, W = bgr.shape[:2]
            return [DetectedFace((0.1, 0.1, 39 / W, 60 / H), 0.9, WHO["red"], FaceAttrs()),
                    DetectedFace((0.5, 0.1, 41 / W, 60 / H), 0.9, WHO["green"], FaceAttrs())]

    kit.make_video(lib / "a.mp4", [(6, "")])
    scan(db, Engine)
    r, = db.q("SELECT x FROM faces")
    assert r[0] == 0.5


def test_a_detector_that_fails_on_everything_keeps_the_old_faces(db, lib):
    kit.make_video(lib / "a.mp4", [(4, "red")])
    scan(db)
    before = [f.id for f in db.faces_in_photo(row(db, "a.mp4")["id"])]
    kit.make_video(lib / "a.mp4", [(6, "red")])

    class Broken(FakeEngine):
        def detect(self, bgr):
            raise kit.cv2.error("no")

    scan(db, Broken)
    r = row(db, "a.mp4")
    assert r["error"] == "Face detection failed" and r["faces_done"] == 1
    assert [f.id for f in db.faces_in_photo(r["id"])] == before and state(db) == []


def test_models_that_cannot_be_loaded_end_the_scan(db, lib):
    kit.make_video(lib / "a.mp4", [(4, "red")])

    def engine():
        raise RuntimeError("the models are missing")

    with pytest.raises(RuntimeError, match="models are missing"):
        scan(db, engine)
    assert row(db, "a.mp4")["faces_done"] == 0 and state(db) == []


# ---- RulZ dies -----------------------------------------------------------------------------------------------------
CHILD = """
import itertools, os, sys
sys.path[:0] = [{app!r}, {tests!r}]
import conftest
os.environ["RULZ_DATA_DIR"] = {data!r}
import test_video_scan as t
from rulz import scanner, video
scanner.VIDEO_SAVE_EVERY = 0
n = itertools.count(1)
class Dies(t.FakeEngine):
    def detect(self, bgr):
        if next(n) == {frames}:
            os._exit(9)
        return super().detect(bgr)
if {frames} == 0:
    video.look = lambda *a: os._exit(9)
db = t.Database()
t.scan(db, Dies)
db.close()
"""


def dies(data_dir, frames: int) -> bool:
    """A scan in a process of its own that dies at this frame (0: while the video is listed). False: it got through."""
    tests = Path(__file__).resolve().parent
    code = CHILD.format(app=str(tests.parent), tests=str(tests), data=str(data_dir), frames=frames)
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert done.returncode in (0, 9), done.stderr
    return done.returncode == 9


@pytest.mark.parametrize("frames", [0, 1])
def test_a_video_that_brings_rulz_down_twice_is_left_alone(db, lib, data_dir, frames):
    flickering(lib / "v.mp4", LONG)
    kit.make_video(lib / "z.mp4", [(90, "blue")])
    assert dies(data_dir, frames)
    (_, pos, tries, tried), = state(db)
    assert (pos, tries, tried) == (None, 0, -1)
    assert dies(data_dir, frames)
    assert state(db)[0][2:] == (1, -1)
    scan(db)  # the third scan leaves it, and gets to the others
    r = row(db, "v.mp4")
    assert r["error"] == "RulZ stopped twice while reading this video" and r["faces_done"] == 1
    assert row(db, "z.mp4")["faces_done"] == 1 and row(db, "z.mp4")["error"] is None and state(db) == []
    scan(db)
    assert row(db, "v.mp4")["error"]  # still
    flickering(lib / "v.mp4", LONG[:3])  # another file: another chance
    scan(db)
    assert row(db, "v.mp4")["error"] is None and db.faces_in_photo(r["id"])


def test_dying_over_and_over_but_further_each_time_is_no_reason(db, lib, data_dir, undisturbed):
    """Power cuts during a long video: each time it goes on from the last point, and it is never given up."""
    put(lib, undisturbed[0])
    places = []
    while dies(data_dir, 13):
        (_, pos, tries, _), = state(db)
        places.append(pos)
        assert pos is not None and tries == 0
        assert len(places) < 12
    assert len(places) >= 2 and places == sorted(set(places))
    assert row(db, "v.mp4")["error"] is None
    assert appearances(db, "v.mp4") == undisturbed[1]


def test_a_locked_library_is_not_a_crash(db, lib, monkeypatch):
    """The end of an attempt couldn't be written: RulZ is still running, so it didn't die on the video."""
    flickering(lib / "v.mp4", LONG)
    sync(db)
    scanner.list_videos(db, lambda *a: None, lambda: None, never)
    pid = row(db, "v.mp4")["id"]
    for _ in range(3):
        scanner._begun_here.add((str(db.path), pid))
        db.x("INSERT OR REPLACE INTO video_state(photo_id, fp, tries, tried_pos) SELECT id, fp, 1, -1 FROM photos")
        scanner._find_crashes(db)
        assert row(db, "v.mp4")["error"] is None
    scanner._begun_here.clear()
    scanner._find_crashes(db)
    assert row(db, "v.mp4")["error"]


def test_what_is_saved_about_an_older_file_is_not_used(db, lib):
    kit.make_video(lib / "v.mp4", [(8, "red")])
    sync(db)
    scanner.list_videos(db, lambda *a: None, lambda: None, never)
    pid = row(db, "v.mp4")["id"]
    old = video.Tracker(0.36)
    old.add(0, [kit.face(0, WHO["blue"])])
    old.add(2000, [kit.face(2000, WHO["blue"])])
    for fp, data in (("another file", old.dump()), (row(db, "v.mp4")["fp"], "{damaged")):
        db.x("UPDATE photos SET faces_done=0")
        db.x("INSERT OR REPLACE INTO video_state(photo_id, fp, pos_ms, data) VALUES(?,?,6000,?)", (pid, fp, data))
        scanner.process_videos(db, lambda *a: None, lambda: None, never, FakeEngine)
        f, = db.faces_in_photo(pid)
        assert (f.from_ms, f.to_ms) == (0, 6000)


# ---- a changed video -----------------------------------------------------------------------------------------------
def app(start, end, v, best=None):
    return video.Appearance(kit.face(start if best is None else best, v), start, end, 3)


def test_the_users_work_goes_to_the_face_that_looks_the_same(db, lib):
    clip(lib / "a.mp4")
    sync(db)
    pid = row(db, "a.mp4")["id"]
    people = {n: db.create_person(n) for n in ("Mom", "Dad", "Eve", "Auto")}
    like = {n: kit.vec(*np.eye(8)[i]) for i, n in enumerate(("Mom", "Dad", "junk", "Auto", "gone", "asked", "new"))}
    with db.transaction():
        ids = scanner._replace_appearances(db, pid, [
            app(0, 10_000, like["Mom"]), app(50_000, 60_000, like["Dad"]), app(60_000, 62_000, like["junk"]),
            app(70_000, 80_000, like["Auto"]), app(90_000, 95_000, like["gone"]), app(96_000, 99_000, like["asked"])])
    mom, dad, junk, auto, gone, asked = ids
    db.assign_faces([mom], people["Mom"])
    db.assign_faces([dad], people["Dad"])
    db.assign_faces([gone], people["Eve"])
    db.ignore_faces([junk])
    db.x("UPDATE faces SET person_id=?, assigned_by='auto' WHERE id=?", (people["Auto"], auto))
    db.reject_faces([asked], people["Mom"])
    db.x("UPDATE people SET cover_face_id=? WHERE id=?", (dad, people["Dad"]))
    with db.transaction():  # cut: everyone is somewhere else, and Mom is in it twice
        new = scanner._replace_appearances(db, pid, [
            app(0, 5000, like["Dad"]), app(4000, 9000, like["Mom"], best=6000), app(30_000, 40_000, like["Mom"]),
            app(50_000, 51_000, like["junk"]), app(52_000, 60_000, like["Auto"]), app(61_000, 64_000, like["asked"]),
            app(90_000, 95_000, like["new"])])
    got = {r["id"]: r for r in db.q("SELECT * FROM faces WHERE photo_id=?", (pid,))}
    assert sorted(got) == new and not set(new) & set(ids)
    assert [(got[i]["person_id"], got[i]["assigned_by"], got[i]["ignored"]) for i in new] == [
        (people["Dad"], "user", 0), (people["Mom"], "user", 0), (None, None, 0), (None, got[new[3]]["assigned_by"], 1),
        (people["Auto"], "auto", 0), (None, got[new[5]]["assigned_by"], 0), (None, None, 0)]
    assert (new[5], people["Mom"]) in db.rejected_pairs()
    assert db.person(people["Dad"]).cover_face_id == new[0]
    assert all(config.face_crop_path(i).exists() for i in new)
    assert not any(config.face_crop_path(i).exists() for i in ids)


def test_the_users_choice_comes_before_an_automatic_one(db, lib):
    clip(lib / "a.mp4")
    sync(db)
    pid = row(db, "a.mp4")["id"]
    auto, mom = db.create_person("Auto"), db.create_person("Mom")
    v = kit.vec(1)
    with db.transaction():
        first, second = scanner._replace_appearances(db, pid, [app(0, 2000, v), app(30_000, 40_000, v)])
    db.x("UPDATE faces SET person_id=?, assigned_by='auto' WHERE id=?", (auto, first))
    db.assign_faces([second], mom)
    with db.transaction():
        new, = scanner._replace_appearances(db, pid, [app(0, 2000, v)])
    r = db.one("SELECT person_id, assigned_by FROM faces WHERE id=?", (new,))
    assert tuple(r) == (mom, "user")


def test_two_decisions_about_look_alikes_are_both_kept(db, lib):
    """Two old faces that look most like the same new one: the second goes to the other new face that looks like it."""
    clip(lib / "a.mp4")
    sync(db)
    pid = row(db, "a.mp4")["id"]
    mom, aunt = db.create_person("Mom"), db.create_person("Aunt")
    v, near = kit.vec(1), kit.vec(1, 0.6)
    with db.transaction():
        one, two = scanner._replace_appearances(db, pid, [app(0, 2000, v), app(30_000, 40_000, v)])
    db.assign_faces([one], mom)
    db.assign_faces([two], aunt)
    with db.transaction():
        new = scanner._replace_appearances(db, pid, [app(0, 2000, v), app(50_000, 60_000, near)])
    assert [tuple(db.one("SELECT person_id, assigned_by FROM faces WHERE id=?", (i,))) for i in new] == [
        (mom, "user"), (aunt, "user")]


def test_a_detector_that_fails_after_a_stop_is_no_failed_video(db, lib, save_always):
    """Nobody in the frames before the stop, and the detector fails on all after it: the same as in one go."""
    kit.make_video(lib / "a.mp4", [(60,)])
    sync(db)
    scanner.list_videos(db, lambda *a: None, lambda: None, never)
    assert read_until(db, stop_after_frames=12)  # (at most 8 are in the works: at least 4 were looked at)
    assert state(db)[0][1] is not None

    class Broken(FakeEngine):
        def detect(self, bgr):
            raise kit.cv2.error("no")

    scanner.process_videos(db, lambda *a: None, lambda: None, never, Broken)
    r = row(db, "a.mp4")
    assert r["error"] is None and r["faces_done"] == 1


def test_reading_a_video_writes_nothing_beside_it(db, lib):
    flickering(lib / "v.mp4", LONG)
    before = [(e.name, e.stat().st_size, e.stat().st_mtime_ns) for e in os.scandir(lib)]
    threads = set(threading.enumerate())  # earlier tests may have left some: only new ones are the scan's
    scan(db)
    assert [(e.name, e.stat().st_size, e.stat().st_mtime_ns) for e in os.scandir(lib)] == before
    assert set(threading.enumerate()) <= threads  # the pool is gone


def test_photos_read_before_are_not_touched_by_the_video_passes(db, lib):
    photo(lib / "a.jpg")
    scan(db)
    before = tuple(row(db, "a.jpg"))
    kit.make_video(lib / "b.mp4", [(4, "red")])
    scan(db)
    assert tuple(row(db, "a.jpg")) == before
    assert imaging.load(str(lib / "a.jpg"), 100).full_size == (64, 48)
