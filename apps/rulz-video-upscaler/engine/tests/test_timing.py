"""Videos that are not what they say: a wrong or changing frame rate, sound that starts earlier or later, half pictures,
damaged spots. The picture at every beep has to be the one that was there in the source."""
import json
import re

import numpy as np
import pytest

from pictures import beeping, frames, heard, number_of
from test_job import bench, box  # noqa: F401
from upscaler import media, timing
from upscaler.errors import UserError


def near(numbers, wanted, within=1):
    return len(numbers) == len(wanted) and all(abs(a - b) <= within for a, b in zip(numbers, wanted))


# ---- the clock ----

FILM = 24000 / 1001


@pytest.mark.parametrize("times, stated, fps, start, steady", [
    (np.arange(300) / 30, 30, 30, 0, True),
    (np.arange(3000) / 29.97003, 29.97, 30000 / 1001, 0, True),
    (np.arange(3000) / 30, 29.97, 30, 0, True),  # the note is wrong by a thousandth
    ((np.arange(240) * 5 + 1) // 2 / 60000 * 1001, 29.97, FILM, None, True),  # film on a DVD: shown for 2 and 3 half pictures in turn
    (np.round(np.arange(300) / 30, 3) + 0.8, 0, 30, 0.8, True),  # thousandths, and a late start
    (np.arange(75) * 7 // 1 / 105, 16.67, 15, 0, True),
    (np.arange(20) * 1.5, 0.67, 1 / 1.5, 0, True),  # a slide show
    ([0, 3, 7, 12, 15, 19, 24, 27], 0.25, 10, 0, False),  # one whose slides stay for 3 to 5 seconds
    (np.arange(3000) / 29.983, 29.98, 29.983, 0, True),
    ((np.arange(300) * 100 // 3 + np.tile([0, 14], 150)) / 1000, 60, 30, None, True),  # a browser's recording
    (np.concatenate([np.arange(150) / 30, 5 + np.arange(30) / 6]), 18, 30, 0, False),  # a screen that stands still in the second half
    (np.concatenate([np.arange(150) / 30, 5 + np.arange(120) / 24]), 27, 30, 0, False),  # a phone in the dark
    (np.delete(np.arange(6000) / 119.88012, [700, 701, 702]), 119.88, 120000 / 1001, 0, False),  # damaged
    ([4.2], 25, 25, 4.2, True),
    ([1.0, 1.0, 1.0], 25, 25, 1.0, True),
])
def test_the_clock_comes_from_the_pictures(times, stated, fps, start, steady):
    found = timing.clock(times, stated)
    assert found[0] == pytest.approx(fps, rel=0.0002) and found[2] == steady
    assert start is None or found[1] == pytest.approx(start, abs=0.001)


def test_pictures_are_held_until_the_next_one():
    times = [0, 0.1, 0.2, 0.5, 0.52, 0.6]
    assert timing.held(times, 10).tolist() == [0, 1, 2, 2, 2, 4, 5]
    assert timing.held(times, 10, last=0.3).tolist() == [0, 1, 2, 2, 2, 4, 5, 5, 5]


# ---- reading ----

CHANGING = "select='lt(n,150)+not(mod(n,5))'"  # 30 pictures a second for 5 seconds, then 6


def changing(target, what=CHANGING):
    return beeping(target, "-map", "0:v", "-map", "1:a", "-vf", what, "-fps_mode", "passthrough", "-enc_time_base", "1/90000", "-c:v", "libx264", "-g", "30",
                   "-c:a", "aac")


def test_everything_that_reads_a_changing_video_counts_alike(tmp_path, work):
    path = changing(tmp_path / "screen.mp4")
    told = work.describe(path)
    cuts, clip = work.cuts(path)
    assert (clip.fps, clip.steady, clip.frames) == (30, False, 296) and cuts[0] == 0 and told["fps"] == 30
    shown = [number_of(frame) for frame in media.frames_of(clip)]
    assert shown == [n if n < 150 else n // 5 * 5 for n in range(296)]
    wanted = [0, 7, 149, 153, 155, 290, 295]
    files = work.thumbs(path, wanted, 320)
    assert [number_of(media.read_image(file)) for file in files] == [shown[number] for number in wanted]
    assert work.describe(path)["frames"] == 296 and work.describe(path)["counted"]


def test_a_film_dvd_is_not_read_by_the_rate_it_names(tmp_path, work):
    """The same with a file ffmpeg writes easily: two pictures of three, at the times of film on a DVD."""
    path = changing(tmp_path / "film.mkv", "setpts='floor((N*5+1)/2)*1001/60000/TB'")
    _, clip = work.cuts(path)
    assert clip.fps == pytest.approx(FILM) and clip.steady and clip.frames == 300
    files = work.thumbs(path, [0, 1, 2, 3, 100, 299], 320)
    assert [number_of(media.read_image(file)) for file in files] == [0, 1, 2, 3, 100, 299]


def test_half_pictures_become_whole_ones(tmp_path, work):
    source = str(tmp_path / "source.mp4")
    assert media.run(["-f", "lavfi", "-t", "0.6", "-i", "testsrc2=size=640x480:rate=50", "-vf", "scroll=horizontal=0.02", "-c:v", "libx264", source])[0]
    tape, whole = str(tmp_path / "tape.mpg"), str(tmp_path / "whole.mp4")
    assert media.run(["-i", source, "-vf", "interlace=scan=tff:lowpass=off", "-c:v", "mpeg2video", "-flags", "+ildct+ilme", "-q:v", "2", "-an", tape])[0]
    assert media.run(["-i", source, "-vf", "setfield=tff", "-x264-params", "tff=1", "-c:v", "libx264", "-an", whole])[0]  # only marked so

    def comb(clip):
        picture = next(media.frames_of(clip)).astype(int)[230:270]
        return np.abs(picture[1:-1:2] * 2 - picture[:-2:2] - picture[2::2]).mean()
    clip = work.cuts(tape)[1]
    assert clip.interlaced and clip.frames == 15
    assert comb(clip) < comb(media.probe(tape)) / 3
    assert not work.cuts(whole)[1].interlaced


def test_small_pictures_show_the_frame_that_was_asked_for(tmp_path, work):
    """ffmpeg enters TS files too late, and in a pause no picture starts for seconds."""
    wanted = [0, 1, 45, 90, 135, 299]
    for name in ("steady.ts", "steady.m2ts", "steady.mpg", "steady.avi"):
        kind = ["-c:v", "mpeg2video", "-q:v", "2"] if name.endswith("mpg") else ["-c:v", "libx264"]
        path = beeping(tmp_path / name, "-map", "0:v", "-map", "1:a", *kind, "-g", "60", "-c:a", "mp2")
        files = work.thumbs(path, wanted, 320)
        assert [number_of(media.read_image(file)) for file in files] == wanted, name
    pause = changing(tmp_path / "pause.mp4", "select='lt(n,100)+gte(n,250)'")
    clip = work.cuts(pause)[1]
    assert (clip.frames, clip.fps) == (300, 30)
    files = work.thumbs(pause, [99, 120, 200, 249, 250], 320)
    assert [number_of(media.read_image(file)) for file in files] == [99, 99, 99, 99, 250]


def test_the_last_picture_is_not_lost(tmp_path, work):
    """ffmpeg's fps filter leaves a picture out that is shown for less than half a frame at the end."""
    path = changing(tmp_path / "end.mkv", "select='lt(n,20)+gt(n,20)*not(mod(n,2))*lt(n,293)+eq(n,299)'")
    clip = work.cuts(path)[1]
    shown = [number_of(frame) for frame in media.frames_of(clip)]
    assert not clip.steady and shown[-1] == 299 and number_of(media.picture_at(clip, clip.frames - 1)) == 299


def test_small_pictures_of_a_first_look_are_not_used_after_the_count(tmp_path, work):
    path = changing(tmp_path / "dark.mp4", "select='lt(n,150)*not(mod(n,2))+gte(n,150)'")  # 15 pictures a second, then 30
    assert work.describe(path)["fps"] == 15 and not work.describe(path)["counted"]
    assert number_of(media.read_image(work.thumbs(path, [60], 320)[0])) == 120
    work.cuts(path)
    assert work.describe(path)["fps"] == 30
    assert number_of(media.read_image(work.thumbs(path, [60], 320)[0])) == 60


def test_the_window_gets_a_copy_when_the_files_clock_starts_late(tmp_path, work):
    plain = beeping(tmp_path / "plain.mp4")
    pieces = str(tmp_path / "piece%d.mp4")
    assert media.run(["-i", plain, "-c", "copy", "-f", "segment", "-segment_time", "4", pieces])[0]
    first, second = work.describe(plain), work.describe(pieces % 1)
    assert first["playable"] and media.probe(pieces % 1).zero > 1 and not second["playable"] and second["start"] < 0.1
    copy = media.probe(work.preview(pieces % 1))
    assert copy.zero < 0.01 and media.playable(copy)


def test_a_damaged_spot_does_not_end_the_video(tmp_path, work):
    path = beeping(tmp_path / "bad.mp4", "-map", "0:v", "-c:v", "libx264", "-g", "30", "-an")
    with open(path, "r+b") as file:
        data = file.read()
        at = data.index(b"mdat") + (len(data) - data.index(b"mdat")) // 3
        file.seek(at)
        file.write(b"\xff" * 3000)
    _, clip = work.cuts(path)
    assert abs(clip.frames - 300) <= 1 and len(list(media.frames_of(clip))) == clip.frames


def test_a_recording_that_does_not_say_its_length(tmp_path, work):
    path = beeping(tmp_path / "live.webm", "-map", "0:v", "-c:v", "libvpx", "-deadline", "realtime", "-cpu-used", "8", "-live", "1")
    assert not re.search(r"Duration: \d", media.run(["-i", path])[1])
    told = work.describe(path)
    assert (told["frames"], told["fps"], told["seconds"]) == (300, 30.0, 10.0)


# ---- whole renders ----

LATE = ("-map", "0:v", "-map", "2:a", "-c", "copy")


@pytest.mark.parametrize("name", ["late.mkv", "late.mp4", "late.ts"])
def test_a_late_picture_stays_with_its_sound(bench, tmp_path, name):  # noqa: F811
    plain = beeping(tmp_path / "plain.mp4")
    source = str(tmp_path / name)
    assert media.run(["-itsoffset", "0.8", "-i", plain, "-i", plain, "-map", "0:v", "-map", "1:a", "-c", "copy", source])[0]
    assert near(heard(source), [36, 126, 216])
    result = bench.done(source, boxes=[box(keys={"0": [160, 90]})])
    assert near(heard(result["files"][0]), [36, 126, 216]) and result["note"] is None
    assert result["spots"][0]["points"][0][0] == pytest.approx(0.8 / 10.8, abs=0.01)
    apart = bench.done(source, how="apart", cuts=[0, 100, 200])
    assert near(heard(apart["files"][1]), [126]) and near(heard(apart["files"][2]), [216])
    copy = bench.work.preview(source)
    assert near(heard(copy), [36, 126, 216])


@pytest.mark.parametrize("name", ["late.mkv", "late.mp4", "late.ts"])
def test_a_late_sound_stays_with_its_picture(bench, tmp_path, name):  # noqa: F811
    plain = beeping(tmp_path / "plain.mp4")
    source = str(tmp_path / name)
    assert media.run(["-i", plain, "-itsoffset", "0.8", "-i", plain, "-map", "0:v", "-map", "1:a", "-c", "copy", source])[0]
    assert near(heard(bench.done(source)["files"][0]), [84, 174, 264])
    apart = bench.done(source, how="apart", cuts=[0, 100, 200])
    assert [near(heard(file), [number]) for file, number in zip(apart["files"], (84, 174, 264))] == [True] * 3


def test_a_changing_video_stays_with_its_sound(bench, tmp_path):  # noqa: F811
    source = changing(tmp_path / "screen.mp4")
    result = bench.done(source)
    assert near(heard(result["files"][0]), [60, 150, 240])
    assert result["note"] == "The video does not run evenly. The result has a steady 30 frames per second."
    joined = bench.done(source, cuts=[0, 160], skipped=[0])
    assert near(heard(joined["files"][0]), [60, 150, 240])


def pieces(tmp_path, kind, *second):
    """Two recordings stuck together, byte for byte. second: how the clock of the second one starts."""
    plain = beeping(tmp_path / "plain.mp4")
    coded = ["-c:v", "mpeg2video", "-q:v", "2", "-c:a", "mp2"] if kind == "mpg" else ["-c:v", "libx264", "-g", "30", "-c:a", "aac"]
    joined = tmp_path / f"joined.{kind}"
    with open(joined, "wb") as file:
        for part, (cut, when) in enumerate([(["-t", "5"], []), (["-ss", "5"], second)]):
            made = tmp_path / f"{part}.{kind}"
            assert media.run([*cut, "-i", plain, *coded, *when, str(made)])[0]
            file.write(made.read_bytes())
    return str(joined)


@pytest.mark.parametrize("kind, second", [("ts", ()), ("mpg", ()), ("ts", ("-output_ts_offset", "60")), ("ts", ("-output_ts_offset", "6000"))])
def test_a_recording_made_of_pieces_stays_whole(bench, tmp_path, kind, second):  # noqa: F811
    source = pieces(tmp_path, kind, *second)
    told = bench.work.describe(source)
    assert abs(told["frames"] - 300) < 4 and told["path"] == source and not told["playable"]
    result = bench.done(source)
    shown = [number_of(frame) for frame in frames(result["files"][0])]
    assert abs(len(shown) - 300) < 4 and set(range(300)) - set(shown) <= {149, 150}
    assert near(heard(result["files"][0]), [60, 150, 240], 2) and result["before"] == source
    assert near(heard(bench.work.preview(source)), [60, 150, 240], 2)
    files = bench.work.thumbs(source, [10, 200], 320)
    assert near([number_of(media.read_image(file)) for file in files], [10, 200])
    bench.work.clear()  # the copy with one clock is made again
    assert number_of(media.read_image(bench.work.thumbs(source, [200], 320)[0])) in (199, 200, 201)


def test_slides_stay_with_the_words_about_them(bench, tmp_path):  # noqa: F811
    source = changing(tmp_path / "slides.mp4", "select='eq(n,0)+eq(n,50)+eq(n,140)+eq(n,170)+eq(n,260)'")
    result = bench.done(source)
    assert near(heard(result["files"][0]), [50, 140, 170], 0)
    assert result["note"] == "The video does not run evenly. The result has a steady 10 frames per second."


def test_a_slow_gif_stays_slow(bench, tmp_path, video):  # noqa: F811
    source = str(tmp_path / "slides.gif")
    assert media.run(["-i", video((20,)), "-vf", "setpts=N*1.5/TB", "-fps_mode", "passthrough", source])[0]
    made = media.look(media.probe(bench.done(source)["files"][0]))[0]
    assert made.fps == pytest.approx(2 / 3, rel=0.001) and made.frames == 20


def with_a_second_track(tmp_path, *change):
    """Like the videos of new iPhones: an AAC track, and one of a kind that ffmpeg cannot read."""
    path = beeping(tmp_path / "phone.mov", "-map", "0:v", "-map", "1:a", "-map", "1:a", "-c:v", "copy", "-c:a", "aac")
    with open(path, "r+b") as file:
        data = file.read()
        for number in change:
            at = [match.start() + 16 for match in re.finditer(b"stsd", data)][1 + number]
            assert data[at:at + 4] == b"mp4a"
            file.seek(at)
            file.write(b"apac")
            file.seek(data.index(b"wave", at))  # what tells how to read it
            file.write(b"dapa")
    return path


def test_sound_that_cannot_be_read_is_left_out_alone(bench, tmp_path):  # noqa: F811
    result = bench.done(with_a_second_track(tmp_path, 1))
    assert near(heard(result["files"][0]), [60, 150, 240])
    assert result["note"] == "One of the two sound tracks could not be read. The result has the other one."
    result = bench.done(with_a_second_track(tmp_path, 0, 1))
    assert not media.probe(result["files"][0]).audio and result["note"] == "The sound could not be read, so the result has none."


@pytest.mark.parametrize("layout", ["5.1.4", "9.1.6"])
def test_sound_with_many_channels_is_not_lost(bench, tmp_path, layout):  # noqa: F811
    plain = beeping(tmp_path / "plain.mp4")
    source = str(tmp_path / "many.mov")
    assert media.run(["-i", plain, "-map", "0:v", "-map", "0:a", "-map", "0:a", "-c:v", "copy", "-c:a:0", "aac", "-c:a:1", "pcm_s16le",
                      "-filter:a:1", f"aformat=channel_layouts={layout}", source])[0]
    result = bench.done(source)
    assert media._describe(result["files"][0])["audio"] == ["aac", "aac"] and near(heard(result["files"][0]), [60, 150, 240])
    apart = bench.done(source, how="apart", cuts=[0, 100, 200])
    assert near(heard(apart["files"][1]), [150])
    assert result["note"] == apart["note"] == "The sound has more channels than the result can hold, so it has fewer there."


def test_sound_that_cannot_be_written_is_told(bench, tmp_path, monkeypatch):  # noqa: F811
    source, run = beeping(tmp_path / "plain.mp4"), media.run
    monkeypatch.setattr(media, "IN_MP4", ())
    monkeypatch.setattr(media, "run", lambda args, *more: (False, "") if "aac" in args and "null" not in args else run(args, *more))
    result = bench.done(source)
    assert not media.probe(result["files"][0]).audio and result["note"] == "The sound could not be read, so the result has none."


def test_sound_windows_does_not_play_in_an_mp4_is_changed(bench, tmp_path):  # noqa: F811
    source = beeping(tmp_path / "camera.mov", sound="pcm_s16le")
    file = bench.done(source)["files"][0]
    assert media._describe(file)["audio"] == ["aac"] and near(heard(file), [60, 150, 240])


def test_hdr_of_a_moment_is_refused(bench, video):  # noqa: F811
    assert bench.run(video((16,)), mode="hdr")["error"] == "HDR needs a video of at least 17 frames."


def test_a_full_drive_leaves_no_half_picture(tmp_path, monkeypatch):
    def full(*args, **facts):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(media, "replace", full)
    with pytest.raises(OSError):
        media.save_image(np.zeros((40, 40, 3), np.uint8), tmp_path / "a.png")
    assert not list(tmp_path.iterdir())
