import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from pictures import frames, number_of, scene
from upscaler import media
from upscaler.errors import Stopped, UserError


def test_a_video_is_described(video):
    path = video((30,), fps=30000 / 1001)
    seen = media.describe(path)
    assert (seen["kind"], seen["width"], seen["height"], seen["frames"]) == ("video", 320, 180, 30)
    assert seen["fps"] == pytest.approx(29.97, abs=0.001)
    assert seen["audio"] and seen["playable"] and not seen["hdr"]
    assert seen["bytes"] == os.path.getsize(path) and seen["name"] == "clip.mp4"


def test_pictures_come_back_as_they_were_written(tmp_path):
    """Three rounds of saving and reading lose no light and turn no colour."""
    rng = np.random.default_rng(1)
    picture = media.resize(rng.integers(20, 235, (5, 8, 3), dtype=np.uint8), 320, 180)
    now = picture
    for turn in range(3):
        file = str(tmp_path / f"{turn}.mp4")
        with media.Writer(file, 320, 180, 24, crf=4) as writer:
            for _ in range(5):
                writer.write(now)
        now = frames(file)[2]
    lost = now.astype(float) - picture
    assert np.abs(lost.mean(axis=(0, 1))).max() < 0.6, "the picture as a whole changed"
    assert np.abs(lost).mean() < 1.5


def test_every_frame_is_read_in_order(video):
    assert [number_of(frame) for frame in frames(video((40, 25)))] == list(range(65))


def test_a_file_that_is_no_video(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video" * 50)
    with pytest.raises(UserError, match="Could not read bad.mp4"):
        media.probe(str(bad))
    with pytest.raises(UserError, match="not there any more"):
        media.describe(str(tmp_path / "gone.mp4"))


@pytest.mark.parametrize("pixels, height, tags", [
    ("yuv420p(tv, bt709, progressive)", 1080, (1, 1, 1)), ("yuv420p(tv, bt709, progressive)", 480, (1, 1, 1)),
    ("yuv420p(progressive)", 480, (6, 6, 6)), ("yuv420p(progressive)", 1080, (1, 1, 1)), ("yuv420p", 720, (1, 1, 1)),
    ("yuv420p(tv, smpte170m/bt470bg/bt709)", 1080, (6, 5, 1)), ("yuv420p(tv, bt709/unknown/unknown)", 1080, (1, 1, 1)),
    ("gbrp(pc, gbr/unknown/unknown, progressive)", 1080, (6, 1, 13)), ("yuv420p10le(tv, bt2020nc/bt2020/smpte2084)", 2160, (9, 9, 1)),
])
def test_colour_notes(pixels, height, tags):
    assert media.colour_tags(pixels, height) == tags


def test_the_last_step_keeps_pictures_and_brings_sound_speed_and_colours(video, tmp_path):
    source = video((48,), fps=24)
    target = media.seal(source, tmp_path / "out" / "done.mp4", source, 24.0, (1, 1, 1))
    clip = media.probe(target)
    assert clip.audio and clip.frames == 48 and clip.fps == pytest.approx(24)
    assert "bt709" in clip.pixels and clip.tags == (1, 1, 1)
    assert all(np.array_equal(a, b) for a, b in zip(frames(source), frames(target)))
    said = media._describe(target)
    assert "secret folder" not in str(said)
    assert "secret folder" not in open(target, "rb").read().decode("latin-1")


@pytest.mark.parametrize("made_at, fps", [(30, 60), (30, 60000 / 1001), (24, 12), (24, 12.34), (30000 / 1001, 30)])
def test_the_last_step_gives_another_speed_without_encoding(video, tmp_path, made_at, fps):
    source = video((60,), fps=fps)
    slow = str(tmp_path / "slow.mp4")
    with media.Writer(slow, 320, 180, made_at) as writer:
        for frame in frames(source):
            writer.write(frame)
    clip = media.probe(media.seal(slow, tmp_path / "fast.mp4", source, fps, (1, 1, 1), made_at=made_at))
    assert clip.frames == 60 and clip.fps == pytest.approx(fps, rel=0.0001)
    assert all(np.array_equal(a, b) for a, b in zip(frames(slow), frames(clip.path)))


def test_a_part_of_the_sound(video, tmp_path):
    source = video((48,))
    silent = video((24,), name="silent.mp4", sound=False)
    target = media.seal(silent, tmp_path / "part.mp4", source, 24.0, (1, 1, 1), sound_from=1.0, seconds=1.0)
    said = media._describe(target)
    assert said["audio"] and said["seconds"] == pytest.approx(1.0, abs=0.08)


def test_no_sound_is_fine(video, tmp_path):
    source = video((20,), sound=False)
    assert not media.probe(media.seal(source, tmp_path / "quiet.mp4", source, 24.0, (1, 1, 1))).audio


def test_small_pictures(video, tmp_path):
    files = media.thumbs(video((40,)), [0, 33, 7, 9999, 7], 160, str(tmp_path / "thumbs"))
    assert files[3] is None and files[2] == files[4]
    for file, wanted in zip(files, (0, 33, 7)):
        image = media.read_image(file)
        assert image.shape == (90, 160, 3) and number_of(image) == wanted


def test_a_copy_for_the_window(video, tmp_path):
    source = video((30,))
    copy = media.probe(media.preview(source, str(tmp_path / "previews" / "a.mp4")))
    assert media.playable(copy) and copy.frames == 30 and copy.audio
    assert [number_of(frame) for frame in frames(copy.path)] == list(range(30))


def test_pictures_with_any_name(tmp_path):
    picture = scene(1, 5, 64, 48)
    file = media.save_image(picture, tmp_path / "Zoë naïve 日本.png")
    assert np.array_equal(media.read_image(file), picture)
    assert media.describe(file)["kind"] == "image"


def test_see_through_parts_become_white(tmp_path):
    whole = np.zeros((40, 40, 4), np.uint8)
    whole[:, 20:, 3] = 255
    cv2.imencode(".png", whole)[1].tofile(tmp_path / "a.png")
    seen = media.read_image(tmp_path / "a.png")
    assert seen[5, 5].tolist() == [255, 255, 255] and seen[5, 30].tolist() == [0, 0, 0]


def test_frame_rates():
    assert [media.rate(fps) for fps in (24, 24000 / 1001, 29.97002997, 25.0, 12.5)] == ["24", "24000/1001", "30000/1001", "25", "25/2"]


def test_a_failed_write_leaves_nothing(tmp_path):
    with pytest.raises(ZeroDivisionError):
        with media.Writer(tmp_path / "a.mp4", 64, 64, 24) as writer:
            writer.write(np.zeros((64, 64, 3), np.uint8))
            raise ZeroDivisionError
    assert os.listdir(tmp_path) == []


def test_a_list_of_other_files_is_not_a_video(video, tmp_path, work):
    other = Path(video((12,), name="other.mp4"))
    lists = {"concat.mp4": f"ffconcat version 1.0\nfile {other.name}\n", "hls.ts": "#EXTM3U\n#EXT-X-TARGETDURATION:9\n#EXTINF:9,\nother.mp4\n", "bom.mkv": "\ufeff \n#EXTM3U\nother.mp4\n",
             "dash.mp4": '<?xml version="1.0"?><MPD><BaseURL>other.mp4</BaseURL></MPD>', "sdp.mov": "v=0\nc=IN IP4 127.0.0.1\nm=video 5004 RTP/AVP 96\n",
             "zero.mp4": "ffconcat version 1.0\n#\0\nfile other.mp4\n", "late.mp4": "x" * 50 + "<MPD>\0" + "y" * 9000, "long.mp4": "ffconcat version 1.0\n" + "# nothing\n" * 2000 + "file other.mp4\n"}
    for name, text in lists.items():
        (other.parent / name).write_bytes(text.encode())
        for look in (media.probe, work.readable, work.describe, work.cuts):
            with pytest.raises(UserError, match="a list of other files"):
                look(str(other.parent / name))
    assert media.probe(str(other)).frames == 12


@pytest.mark.parametrize("suffix", [".mp4", ".mov", ".mkv", ".webm", ".avi", ".wmv", ".mpg", ".ts", ".m2ts", ".gif"])
def test_every_real_kind_still_opens(video, tmp_path, work, suffix):
    source = video((12,), name="source.mp4", sound=False)
    target = str(tmp_path / f"real{suffix}")
    worked, said = media.run(["-i", source, *(["-c:v", "libvpx-vp9", "-cpu-used", "8"] if suffix == ".webm" else []), *(["-r", "25"] if suffix == ".mpg" else []), target])
    assert worked, said
    assert work.describe(target)["width"] == 320


def test_reading_far_into_a_file_ends_when_nobody_waits(video, tmp_path):
    source, target = video((3000,), sound=False), str(tmp_path / "long.avi")
    assert media.run(["-i", source, "-c:v", "mpeg4", target])[0]

    def check():
        raise Stopped()
    with pytest.raises(Stopped):  # all frames before it are counted
        next(media.small_frames(media.probe(target), 320, 180, 2990, 5, check=check))
    assert not media._running and len(list(media.small_frames(media.probe(target), 320, 180, 2990, 5, check=lambda: None))) == 5
