"""Making missing thumbnails and face pictures again: the same files as the scan made, and no row of the library
changes."""
import errno
import json
import os
import shutil

import numpy as np
import pytest
from PIL import Image

from rulz import backup, config, imaging, rebuild, scanner, video
from test_backup import dump
from test_restore import tree
from test_video_scan import FakeEngine
import test_video as kit


def never():
    return False


def quiet(*_):
    pass


def picture(path, *people, size=(320, 240), seed=1):
    """A photo of these (see test_video.picture), with some noise so that two are never the same."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = kit.picture(*people, size=size)[:, :, ::-1].astype(int)
    img = img + np.random.default_rng(seed).integers(0, 12, img.shape)
    Image.fromarray(img.clip(0, 255).astype(np.uint8)).save(path, quality=95)


def scan(db):
    scanner.sync_files(db, quiet, never)
    scanner.process_pending(db, quiet, quiet, never, FakeEngine)
    scanner.list_videos(db, quiet, quiet, never)
    scanner.process_videos(db, quiet, quiet, never, FakeEngine)


def pictures():
    root = config.data_dir()
    return {f"{d}/{k}": v for d in ("thumbs", "faces") for k, v in tree(root / d).items()}


def forget():
    for d in ("thumbs", "faces"):
        shutil.rmtree(config.data_dir() / d, ignore_errors=True)


def run(db, **kw):
    db.set_setting(backup.REBUILD_KEY, "1")
    before = {t: r for t, r in dump(db.path).items() if t != "settings"}
    made = rebuild.rebuild_files(db, kw.pop("progress", quiet), kw.pop("should_stop", never), **kw)
    assert {t: r for t, r in dump(db.path).items() if t != "settings"} == before  # no row is ever changed
    return made


@pytest.fixture
def lib(db, tmp_path):
    folder = tmp_path / "Bilder ü 写真"
    for i, people in enumerate([("red", "green"), ("blue", ""), ("green", "blue")]):
        picture(folder / f"foto {i}.jpg", *people, seed=i)
    db.add_folder(str(folder))
    scan(db)
    assert db.one("SELECT COUNT(*) FROM faces")[0] == 5
    db.folder = folder
    return db


def photo_id(db, name):
    return next(r["id"] for r in db.q("SELECT id, path FROM photos") if os.path.basename(r["path"]) == name)


def test_the_same_files_come_back(lib):
    was = pictures()
    assert len(was) == 3 + 5
    forget()
    heard = []
    steps = []
    assert run(lib, rewritten=lambda p, f: heard.append((p, f)), progress=lambda *a: steps.append(a)) == 8
    assert pictures() == was
    assert sorted(i for p, _ in heard for i in p) == [1, 2, 3]
    assert sorted(i for _, f in heard for i in f) == [1, 2, 3, 4, 5]
    assert not rebuild.needed(lib) and steps[-1][:2] == (3, 3)


def test_only_what_is_missing_is_made(lib):
    was = pictures()
    config.face_crop_path(2).unlink()
    config.thumb_path(3).write_bytes(b"")                   # the power went before it was written
    config.thumb_path(1).write_bytes(b"not touched")
    assert run(lib) == 2
    assert pictures() == {**was, "thumbs/01/1.jpg": b"not touched"}
    assert run(lib) == 0


def test_a_drawn_face_gets_its_picture_too(lib):
    lib.x("UPDATE faces SET manual=1, x=0.0, y=0.0, w=0.5, h=0.9 WHERE id=1")
    config.face_crop_path(1).unlink()
    assert run(lib) == 1
    want = config.data_dir() / "want.jpg"
    imaging.save_face_crop(imaging.load(lib.photo(1).path, config.DETECT_MAX_SIDE).image, (0, 0, .5, .9), want)
    assert config.face_crop_path(1).read_bytes() == want.read_bytes()


def test_a_folder_that_is_away_is_done_when_it_is_back(lib):
    was = pictures()
    forget()
    os.rename(lib.folder, str(lib.folder) + " away")
    assert run(lib) == 0 and rebuild.needed(lib)
    os.rename(str(lib.folder) + " away", lib.folder)
    assert run(lib) == 8 and not rebuild.needed(lib)
    assert pictures() == was


def test_a_photo_that_is_gone_or_changed_waits(lib):
    forget()
    paths = [lib.photo(i).path for i in (1, 2, 3)]
    away = str(lib.folder.parent / "elsewhere.jpg")
    os.rename(paths[0], away)
    picture(lib.folder / os.path.basename(paths[1]), "red", "red", seed=99)  # another picture under its name
    assert run(lib) == 1 + 2 and rebuild.needed(lib)
    assert set(pictures()) == {"thumbs/03/3.jpg", *(f"faces/{r[0]:02x}/{r[0]}.jpg" for r in lib.q(
        "SELECT id FROM faces WHERE photo_id=3"))}
    os.rename(away, paths[0])
    scan(lib)  # the changed one is analyzed as any changed photo
    run(lib)
    assert not rebuild.needed(lib)
    assert len([k for k in pictures() if k.startswith("thumbs")]) == 3


def test_a_changed_file_of_the_same_size_waits(lib):
    forget()
    path = lib.photo(1).path
    raw = bytearray(open(path, "rb").read())
    raw[-200] ^= 0x55
    open(path, "wb").write(raw)
    os.utime(path, (1.5e9, 1.5e9))
    run(lib)
    assert not config.thumb_path(1).exists() and rebuild.needed(lib)


def test_a_copy_with_a_new_date_is_the_same_photo(lib):
    was = pictures()
    forget()
    for i in (1, 2, 3):
        os.utime(lib.photo(i).path, (1.5e9, 1.5e9))
    assert run(lib) == 8 and pictures() == was


def test_a_bitmap_with_a_new_date_waits_for_the_scan(db, tmp_path):
    """An edit of a BMP doesn't show in its size or fingerprint."""
    picture(tmp_path / "pics" / "a.bmp", "red", "")
    db.add_folder(str(tmp_path / "pics"))
    scan(db)
    forget()
    os.utime(tmp_path / "pics" / "a.bmp", (1.5e9, 1.5e9))
    assert run(db) == 0 and rebuild.needed(db)


def test_a_photo_that_waits_for_its_analysis_is_left_to_it(lib):
    """Its faces may be those of an older version of the file."""
    forget()
    lib.x("UPDATE photos SET faces_done=0 WHERE id=1")
    run(lib)
    assert not config.thumb_path(1).exists() and rebuild.needed(lib)
    assert not any(config.face_crop_path(r[0]).exists() for r in lib.q("SELECT id FROM faces WHERE photo_id=1"))


def test_a_file_that_is_no_picture_doesnt_keep_it_waiting(lib):
    bad = lib.folder / "bad.jpg"
    bad.write_bytes(b"\xff\xd8 broken " * 50)
    scan(lib)
    forget()
    assert lib.one("SELECT error FROM photos WHERE path=?", (str(bad),))[0]
    assert run(lib) == 8 and not rebuild.needed(lib)


def test_one_that_is_locked_for_a_moment_is_done_the_next_time(lib, monkeypatch):
    forget()
    real, locked = imaging.load, lib.photo(2).path

    def load(path, *a, **k):
        if path == locked:
            raise PermissionError(errno.EACCES, "in use", path)
        return real(path, *a, **k)

    with monkeypatch.context() as m:
        m.setattr(imaging, "load", load)
        run(lib)
    assert rebuild.needed(lib) and not config.thumb_path(2).exists()
    run(lib)
    assert not rebuild.needed(lib) and config.thumb_path(2).exists()


def test_photos_on_their_way_to_the_recycle_bin_are_left_alone(lib):
    forget()
    lib.x("INSERT INTO recycle_guards(guard_path, original_path, photo_id) VALUES('g', 'o', 2)")
    run(lib)
    assert not config.thumb_path(2).exists() and rebuild.needed(lib)


def test_it_stops_and_goes_on(lib):
    was = pictures()
    forget()
    asked, heard = [], []

    def stop():
        asked.append(1)
        return len(asked) > 2

    with pytest.raises(scanner.Cancelled):
        run(lib, should_stop=stop, rewritten=lambda p, f: heard.append((p, f)))
    done = pictures()
    assert 0 < len(done) < 8 and rebuild.needed(lib)
    assert sum(len(p) + len(f) for p, f in heard) == len(done)  # the window hears of those that were made
    assert run(lib) == 8 - len(done) and pictures() == was


def test_a_stop_in_the_middle_of_a_file_leaves_no_half_picture(lib, monkeypatch):
    forget()

    class Stop(BaseException):
        pass

    def half(img, dest):
        dest.write_bytes(b"\xff\xd8 half")
        raise Stop

    with monkeypatch.context() as m:
        m.setattr(imaging, "save_thumbnail", half)
        with pytest.raises(Stop):
            run(lib)
    assert not any(k.endswith(".jpg") for k in pictures())
    assert run(lib) == 8


def test_a_full_drive_ends_it_and_it_is_still_to_do(lib, monkeypatch):
    forget()
    calls = []

    def full(img, dest):
        calls.append(1)
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(imaging, "save_thumbnail", full)
    assert run(lib) == 0 and len(calls) == 1 and rebuild.needed(lib)


def test_a_face_the_user_deletes_meanwhile_leaves_no_picture(lib, monkeypatch):
    forget()
    real = imaging.save_face_crop

    def crop(img, box, dest):
        real(img, box, dest)
        lib.x("DELETE FROM faces WHERE id=1")

    monkeypatch.setattr(imaging, "save_face_crop", crop)
    lib.set_setting(backup.REBUILD_KEY, "1")
    rebuild.rebuild_files(lib, quiet, never)
    assert not config.face_crop_path(1).exists() and config.face_crop_path(2).exists()


# ---- videos ----------------------------------------------------------------------------------------------------------
@pytest.fixture
def clip(db, tmp_path):
    kit.make_video(tmp_path / "pics" / "clip.mp4", [(4, "red", ""), (6, "green", "blue")])
    db.add_folder(str(tmp_path / "pics"))
    scan(db)
    assert db.one("SELECT COUNT(*) FROM faces WHERE frame_ms IS NOT NULL")[0] == 3
    return db


def test_a_videos_pictures_come_back(clip):
    was = pictures()
    forget()
    opened = []
    real = video.frame_at

    def frame_at(path, ms, *a, **k):
        opened.append(ms)
        return real(path, ms, *a, **k)

    video.frame_at = frame_at
    try:
        assert run(clip) == 4
    finally:
        video.frame_at = real
    now = pictures()
    assert set(now) == set(was) and now["thumbs/01/1.jpg"] == was["thumbs/01/1.jpg"]
    root = config.data_dir()
    for name in was:
        (root / "was.jpg").write_bytes(was[name])
        a, b = (np.asarray(Image.open(p).convert("RGB"), dtype=int) for p in (root / "was.jpg", root / name))
        assert abs(a - b).mean() < 3, name
    assert len(opened) == len(set(opened)) == clip.one("SELECT COUNT(DISTINCT frame_ms) FROM faces")[0]
    assert not rebuild.needed(clip) and clip.get_setting(rebuild.TRIES_KEY) is None


def test_a_video_nobody_is_looked_for_in_gets_its_thumbnail(clip):
    clip.x("UPDATE photos SET faces_done=0")
    clip.x("DELETE FROM faces")
    forget()
    assert run(clip) == 1 and not rebuild.needed(clip)


def test_a_video_that_waits_for_its_faces_gets_only_its_thumbnail(clip):
    clip.x("UPDATE photos SET faces_done=0")
    forget()
    assert run(clip) == 1 and set(pictures()) == {"thumbs/01/1.jpg"} and rebuild.needed(clip)


@pytest.mark.parametrize("error, meta", [(scanner.DIED_TWICE, 1), ("This isn't a video RulZ can read", 0)])
def test_a_video_that_cant_be_read_is_never_opened(clip, monkeypatch, error, meta):
    clip.x("UPDATE photos SET error=?, meta_done=?", (error, meta))
    forget()
    monkeypatch.setattr(video, "look", None)
    monkeypatch.setattr(video, "frame_at", None)
    assert run(clip) == 0 and not rebuild.needed(clip)


def test_a_video_that_brings_rulz_down_twice_is_left_alone(clip, monkeypatch):
    forget()

    class Died(BaseException):
        pass

    def die(*a):
        raise Died

    real = clip.set_setting

    def dead_afterwards(key, value):  # nothing is written after RulZ died
        if key == rebuild.TRIES_KEY and value == "{}":
            raise Died
        real(key, value)

    monkeypatch.setattr(video, "look", die)
    monkeypatch.setattr(clip, "set_setting", dead_afterwards)
    for n in (1, 2):
        with pytest.raises(Died):
            run(clip)
        assert json.loads(clip.get_setting(rebuild.TRIES_KEY)) == {"1": n}
    assert run(clip) == 0 and not rebuild.needed(clip)  # not opened a third time


def test_after_a_restore_everything_is_made_again(lib, tmp_path):
    """The whole way: backup without face pictures, restore, rebuild."""
    was = pictures()
    lib.rename_person(lib.create_person("x"), "Käthe")
    dest = tmp_path / "backups"
    dest.mkdir()
    path = backup.create(dest, faces=False).path
    lib.close()
    backup.stage_restore(path)
    assert backup.finish_restore().status == "done"
    assert pictures() == {}
    from rulz.db import Database

    db = Database()
    assert rebuild.needed(db)
    assert rebuild.rebuild_files(db, quiet, never) == 8
    assert pictures() == was and not rebuild.needed(db)
    db.close()


# ---- a drive that is full in the middle of a picture -----------------------------------------------------------------
def _noise():
    return Image.fromarray(np.random.default_rng(3).integers(0, 256, (900, 1200, 3), np.uint8))


SAVES = {"thumbnail": lambda dest: imaging.save_thumbnail(_noise(), dest),
         "face": lambda dest: imaging.save_face_crop(_noise(), (.2, .2, .5, .5), dest)}


@pytest.mark.parametrize("what", SAVES)
def test_a_picture_cut_short_is_never_taken_for_a_finished_one(tmp_path, monkeypatch, what):
    """Pillow writes to a file by itself, and doesn't always say that not all of it went there."""
    SAVES[what](tmp_path / "whole.jpg")
    real = Image.Image.save

    def save(self, fp, *a, **k):
        real(self, fp, *a, **k)
        if isinstance(fp, (str, os.PathLike)):  # straight to the disk: the end is missing, and nobody says so
            os.truncate(fp, os.path.getsize(fp) // 2)

    monkeypatch.setattr(Image.Image, "save", save)
    rebuild._write(tmp_path / "a.jpg", SAVES[what])
    assert (tmp_path / "a.jpg").read_bytes() == (tmp_path / "whole.jpg").read_bytes()


@pytest.mark.skipif(os.name == "nt", reason="needs a limit for the size of files")
@pytest.mark.parametrize("what", SAVES)
def test_a_write_that_really_fails_leaves_the_picture_missing(tmp_path, what):
    import resource

    was = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (4096, was[1]))
    try:
        with pytest.raises((rebuild._Later, rebuild._Full)):
            rebuild._write(tmp_path / "a.jpg", SAVES[what])
        with pytest.raises(OSError):  # as the scan saves it
            SAVES[what](tmp_path / "b.jpg")
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, was)
    assert os.listdir(tmp_path) == []
