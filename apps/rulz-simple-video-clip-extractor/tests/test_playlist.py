"""The list behind Next and Previous video (playlist.py): the order, what a folder's list leaves out, fixed copies in
the place of their original, dropped files, and where a step goes.

Run with:  python -m pytest tests   (from the app folder, inside its .venv).
"""
import os
import random

import pytest

import test_core  # noqa: F401  (sets up sys.path)

from simplecut import playlist  # noqa: E402
from simplecut.app import OUTPUT_EXTS, partial_name  # noqa: E402
from simplecut.export import default_output_path, unique_path  # noqa: E402
from simplecut.joins import copy_stem  # noqa: E402
from simplecut.playlist import VIDEO_EXTS, Playlist, is_export, is_partial, natural_key  # noqa: E402
from simplecut.probe import VideoInfo  # noqa: E402


@pytest.fixture
def folder(tmp_path):
    """folder(*names): makes the files (each a second newer than the one before); gives a path in it."""
    d = tmp_path / "videos"
    d.mkdir()
    clock = [1_700_000_000]

    def make(*names):
        for n in names:
            (d / n).parent.mkdir(exist_ok=True)
            (d / n).write_bytes(b"x")
            clock[0] += 1
            os.utime(d / n, (clock[0], clock[0]))
        return str(d / names[0])
    make.dir = d
    return make


def _names(lst, current=None):
    return [os.path.basename(p.path) for p in lst.places(current or lst.first)]


def _walk(lst, at, direction, current=None):
    """The names a step after a step goes to, from the file `at`."""
    current = current or at
    place, out = lst.locate(lst.places(current), at), []
    while (place := lst.step(lst.places(current), place, direction)) is not None:
        out.append(os.path.basename(place.path))
    return out


# ------------------------------------------------------------------ the order
def test_numbers_sort_by_their_value_whatever_the_case():
    want = ["(1).mp4", "1.mp4", "2.mp4", "10.mp4", "Clip.mp4", "clip2.mp4", "CLIP10.mp4", "clip10b.mp4", "movie.mp4"]
    for seed in range(5):
        names = want[:]
        random.Random(seed).shuffle(names)
        assert sorted(names, key=natural_key) == want
    assert sorted(["a (10).mp4", "a (2).mp4", "a.mp4"], key=natural_key) == ["a (2).mp4", "a (10).mp4", "a.mp4"]


def test_the_order_is_total():
    names = ["a1", "a01", "A1", "A01", "a001", "a", "A", "a\u0661", "a\u00b2", "", "1", "01", "a\n1", "\u00c4",
             "\u00e4"]
    assert len({natural_key(n) for n in names}) == len(names)
    want = sorted(names, key=natural_key)
    for seed in range(5):
        random.Random(seed).shuffle(names)
        assert sorted(names, key=natural_key) == want


# ------------------------------------------------------------------ a folder
def test_a_folders_videos_and_nothing_else(folder):
    first = folder("clip10.mp4", "clip2.MKV", "clip1.ts", "notes.txt", "clip3.png", "sub/clip4.mp4", "clip5.mxf")
    lst = Playlist(first)
    assert _names(lst) == ["clip1.ts", "clip2.MKV", "clip10.mp4"]
    folder("clip7.mov")
    os.remove(folder.dir / "clip2.MKV")
    assert _names(lst) == ["clip1.ts", "clip7.mov", "clip10.mp4"]          # (read again every time)


def test_every_extension_of_the_open_dialog_is_listed(folder):
    first = folder(*[f"v{i}{e}" for i, e in enumerate(VIDEO_EXTS)])
    assert len(_names(Playlist(first))) == len(VIDEO_EXTS) == 15
    assert set(VIDEO_EXTS) <= OUTPUT_EXTS
    assert playlist.DIALOG_FILTER == (
        "Video files (*.mp4 *.mkv *.mov *.m4v *.3gp *.avi *.ts *.m2ts *.mts *.webm *.flv *.wmv "
        "*.mpg *.mpeg *.vob);;All files (*.*)")


def test_a_folder_that_cannot_be_read_is_just_the_file(tmp_path):
    gone = str(tmp_path / "gone" / "a.mp4")
    assert _names(Playlist(gone)) == ["a.mp4"] and _walk(Playlist(gone), gone, 1) == []


def test_the_opened_file_is_listed_whatever_its_name(folder):
    folder("a.mp4", "c.mp4")
    for name in ("b.mxf", "b.partial.mp4", "b"):
        p = folder(name)
        lst = Playlist(p)
        assert _names(lst) == ["a.mp4", name, "c.mp4"]
        # also once another one is open: a step back finds it again
        assert _names(lst, str(folder.dir / "c.mp4")) == ["a.mp4", name, "c.mp4"]
        os.remove(p)


# ------------------------------------------------------------------ this app's own files
def test_files_being_written_are_left_out(folder):
    names = [partial_name("a.mp4"), partial_name("a (fixed).mkv"), partial_name(".mp4"), "a.partial_1.mkv"]
    assert all(map(is_partial, names)) and not is_partial("partial.mp4") and not is_partial("a.partial cut.mp4")
    assert _names(Playlist(folder("a.mp4", *names))) == ["a.mp4"]


@pytest.mark.parametrize("video", ["holiday.mp4", "holiday (fixed).mkv", "my_clip_full.mov", "a.b.ts"])
def test_every_name_an_export_gets_is_recognised(folder, video):
    src = folder(video)
    info, made = VideoInfo(path=src, container="mov,mp4"), []
    for whole in (False, True):
        for repaired in (False, True):
            for cropped in (False, True):
                for mode in ("lossless", "nvenc"):
                    for t in (0.0, 7261.237):
                        out = default_output_path(info, t, t + 2.5, mode, None, cropped, whole, repaired)
                        for _ in range(3):              # (the name itself, _1, _2)
                            made.append(folder(os.path.basename(unique_path(out))))
    assert len(set(made)) == len(made) == 96
    assert _names(Playlist(src)) == [video]
    # without the video they were cut from they are videos like any other
    os.remove(src)
    other = folder("zzz.mp4")
    assert len(_names(Playlist(other))) == 1 + len(made)


@pytest.mark.parametrize("name", ["holiday_clip_1.mp4", "holiday_clip_full2.mp4", "holiday_clip_1_0-2_00.mp4",
                                  "holiday_clip_1_00-2_00_crop_repair.mp4", "holiday_clip_full_final.mp4",
                                  "holiday clip_full.mp4", "holidays_clip_full.mp4", "_clip_full.mp4"])
def test_a_name_that_is_only_like_an_export_stays(folder, name):
    assert not is_export(name, {"holiday"})
    assert name in _names(Playlist(folder("holiday.mp4", name)))


def test_someone_who_opens_an_export_sees_the_exports(folder):
    folder("a.mp4", "a_clip_full.mp4", "a_clip_1_00-2_00.mp4", "b.mp4", "b_clip_full.mp4", "b.partial.mp4")
    lst = Playlist(str(folder.dir / "a_clip_full.mp4"))
    full = ["a.mp4", "a_clip_1_00-2_00.mp4", "a_clip_full.mp4", "b.mp4", "b_clip_full.mp4"]
    assert _names(lst) == full and _names(lst, str(folder.dir / "b.mp4")) == full
    os.remove(folder.dir / "a.mp4")
    assert _names(lst) == full[1:]
    assert _names(Playlist(str(folder.dir / "b.mp4"))) == ["a_clip_1_00-2_00.mp4", "a_clip_full.mp4", "b.mp4"]


# ------------------------------------------------------------------ fixed copies
def test_a_fixed_copy_takes_the_place_of_its_original(folder):
    # ("b (fixed).mkv" would stand before "b 2.mp4" by its own name)
    first = folder("a.mp4", "b.ts", "b 2.mp4", "c.mp4")
    copy = folder(os.path.basename(copy_stem("b.ts")) + ".mkv")
    lst = Playlist(first)
    assert _names(lst) == ["a.mp4", "b 2.mp4", "b (fixed).mkv", "c.mp4"]
    assert _walk(lst, first, 1) == ["b 2.mp4", "b (fixed).mkv", "c.mp4"]
    # the original keeps the one place while it is open, and so does each copy
    ts = str(folder.dir / "b.ts")
    assert _names(lst, ts) == ["a.mp4", "b 2.mp4", "b.ts", "c.mp4"]
    assert _walk(lst, ts, 1) == _walk(lst, copy, 1) == ["c.mp4"]
    folder("b (fixed)_2.mkv")
    assert _names(lst) == ["a.mp4", "b 2.mp4", "b (fixed)_2.mkv", "c.mp4"]
    assert _names(lst, copy) == ["a.mp4", "b 2.mp4", "b (fixed).mkv", "c.mp4"]
    # an original that was deleted leaves the copies as they are
    os.remove(ts)
    assert _names(lst) == ["a.mp4", "b (fixed).mkv", "b (fixed)_2.mkv", "b 2.mp4", "c.mp4"]


def test_a_copy_that_may_be_of_another_file_is_listed_by_itself(folder):
    both = ["b (fixed).mkv", "b.mpg", "b.ts"]
    assert _names(Playlist(folder("b.ts", "b.mpg", "b (fixed).mkv"))) == both        # which of them?
    os.remove(folder.dir / "b.mpg")
    assert _names(Playlist(str(folder.dir / "b.ts")), str(folder.dir / "x.mp4")) == ["b (fixed).mkv"]
    folder("b.ts")                                                                    # (written after the copy)
    assert _names(Playlist(str(folder.dir / "b.ts"))) == ["b (fixed).mkv", "b.ts"]
    # no copy of this app: an MP4 has none, and the name has to be exact
    assert len(_names(Playlist(folder("m.mp4", "m (fixed).mkv", "n.ts", "n (fixed) 2.mkv", "n (fixed).mp4")))) == 7


def test_a_copy_saved_in_another_folder(folder, tmp_path):
    first = folder("a.mp4", "b.ts", "c.mp4")
    lst, copy = Playlist(first), tmp_path / "b (fixed).mkv"
    copy.write_bytes(b"x")
    lst.use_copy(str(folder.dir / "b.ts"), str(copy))
    assert [p.path for p in lst.places(first)][1] == str(copy) and len(lst.places(first)) == 3
    assert _walk(lst, str(copy), 1) == ["c.mp4"] and _walk(lst, str(copy), -1) == ["a.mp4"]
    copy.unlink()
    assert _names(lst) == ["a.mp4", "b.ts", "c.mp4"]


# ------------------------------------------------------------------ dropped files
def test_dropped_files_are_just_those_in_order(folder):
    folder("v10.mp4", "v2.mp4", "v3.mp4", "v2_clip_full.mp4", "v1.f4v", "notes.srt", "v2.mp4.txt")
    d = str(folder.dir)
    paths = [os.path.join(d, n) for n in ("v10.mp4", "notes.srt", "v2_clip_full.mp4", "v1.f4v", "v2.mp4", "v2.mp4")]
    lst = Playlist.of_dropped(paths, OUTPUT_EXTS)
    assert lst.dropped and lst.first == os.path.join(d, "v1.f4v")
    assert _names(lst) == ["v1.f4v", "v2.mp4", "v2_clip_full.mp4", "v10.mp4"]
    # nothing that looks like a video: then as they are
    odd = [os.path.join(d, n) for n in ("v2.mp4.txt", "notes.srt")]
    assert _names(Playlist.of_dropped(odd, OUTPUT_EXTS)) == ["notes.srt", "v2.mp4.txt"]


def test_a_dropped_folder_stands_for_its_videos(folder, tmp_path):
    folder("b2.mp4", "b10.mp4", "readme.txt", "sub/deep.mp4")
    other = tmp_path / "another"
    other.mkdir()
    (other / "z.mkv").write_bytes(b"x")
    alone = tmp_path / "alone.mp4"
    alone.write_bytes(b"x")
    lst = Playlist.of_dropped([str(folder.dir), str(alone), str(other)], OUTPUT_EXTS)
    assert _names(lst) == ["alone.mp4", "z.mkv", "b2.mp4", "b10.mp4"]          # (folder by folder)
    assert _names(Playlist.of_dropped([str(folder.dir)], OUTPUT_EXTS)) == ["b2.mp4", "b10.mp4"]
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "x.txt").write_bytes(b"x")
    assert Playlist.of_dropped([str(empty)], OUTPUT_EXTS) is None


def test_a_copy_takes_its_place_among_dropped_files(folder):
    paths = [folder(n) for n in ("b.ts", "a.mp4", "c.mp4")]
    copy = folder("b (fixed).mkv")
    lst = Playlist.of_dropped(paths, OUTPUT_EXTS)
    assert _names(lst) == ["a.mp4", "b.ts", "c.mp4"]                          # (as they were dropped)
    lst.use_copy(paths[0], copy)
    assert _names(lst) == ["a.mp4", "b (fixed).mkv", "c.mp4"]
    assert _names(lst, paths[0]) == ["a.mp4", "b.ts", "c.mp4"]
    lst = Playlist.of_dropped([*paths, copy], OUTPUT_EXTS)
    assert len(_names(lst)) == 4
    lst.use_copy(paths[0], copy)
    assert _names(lst) == ["a.mp4", "b (fixed).mkv", "c.mp4"]


# ------------------------------------------------------------------ steps
def test_a_file_that_went_is_stepped_on_from_where_it_was(folder):
    folder("a.mp4", "b.mp4", "c.mp4", "d.mp4")
    lst = Playlist(str(folder.dir / "a.mp4"))
    b = str(folder.dir / "b.mp4")
    at = lst.locate(lst.places(b), b)
    os.rename(b, folder.dir / "z.mp4")
    places = lst.places(b)
    assert os.path.basename(lst.step(places, at, 1).path) == "c.mp4"
    assert os.path.basename(lst.step(places, at, -1).path) == "a.mp4"
    assert _walk(lst, b, 1) == ["c.mp4", "d.mp4", "z.mp4"]


def test_a_copy_that_went_leaves_its_original_in_the_place(folder):
    first = folder("a.mp4", "b.ts", "b 2.mp4", "c.mp4")
    copy = folder("b (fixed).mkv")
    lst = Playlist(first)
    at = lst.locate(lst.places(copy), copy)
    os.remove(copy)
    places = lst.places(copy)
    assert os.path.basename(lst.step(places, at, 1).path) == "c.mp4"
    assert os.path.basename(lst.step(places, at, -1).path) == "b 2.mp4"


def test_the_exports_of_a_video_the_dialog_does_not_show(tmp_path):
    for n in ("a.mp4", "v.qt", "v_clip_full.mp4"):
        (tmp_path / n).write_bytes(b"x")
    p = str(tmp_path / "v.qt")
    assert [os.path.basename(x.path) for x in Playlist(p).places(p)] == ["a.mp4", "v.qt"]
