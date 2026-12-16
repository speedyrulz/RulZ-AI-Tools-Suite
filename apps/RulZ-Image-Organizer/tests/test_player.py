"""The video player (2.0.0): frames to pictures for every pixel layout, and the real player on a tiny clip.

The conversion tests feed numpy planes (no Qt Multimedia); the player tests use a clip written with OpenCV, muted, so
they pass on a machine with no sound device and no graphics card."""
import os
import time

import cv2
import numpy as np
import pytest

from rulz.ui import player
from rulz.ui.player import LAYOUTS, convert, yuv_matrix


def _wait(qapp, cond, timeout=30):
    end = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > end:
            raise TimeoutError
        qapp.processEvents()
        time.sleep(0.005)


# ---- frames to pictures --------------------------------------------------------------------------------------------
BLOCKS = [(220, 40, 40), (40, 200, 40), (40, 60, 220), (200, 200, 60)]  # four flat blocks of colour (RGB)


def rgb_picture(w=64, h=48):
    """Four flat blocks, big enough that the centre of each is untouched by the chroma of its neighbours."""
    img = np.zeros((h, w, 3), np.uint8)
    img[:h // 2, :w // 2], img[:h // 2, w // 2:], img[h // 2:, :w // 2], img[h // 2:, w // 2:] = BLOCKS
    return img


def to_yuv(rgb, space, full_range):
    """Y, U, V as 8-bit full-size planes: the inverse of what ``convert`` does."""
    m = yuv_matrix(space, full_range)
    a = np.vstack([m, [0, 0, 0, 1]]).astype(np.float64)
    inv = np.linalg.inv(a)
    flat = np.concatenate([rgb.reshape(-1, 3).astype(np.float64), np.ones((rgb.shape[0] * rgb.shape[1], 1))], axis=1)
    yuv = np.clip(np.rint(flat @ inv.T)[:, :3], 0, 255).astype(np.uint8)
    return [yuv[:, i].reshape(rgb.shape[:2]) for i in range(3)]


def pad(rows, extra):
    """Rows as a decoder stores them: each ends in some bytes of padding."""
    return np.concatenate([rows, np.full((rows.shape[0], extra), 7, rows.dtype)], axis=1)


def planes_for(name, rgb, space, full_range):
    layout = LAYOUTS[name]
    y, u, v = to_yuv(rgb, space, full_range)
    step = 2 if layout.chroma_rows == 2 else 1
    u, v = u[::step, ::2], v[::step, ::2]
    if layout.swap:
        u, v = v, u
    if layout.shift:  # 10 bits in the low bits, or 16-bit words with the byte in the top half
        scale = 4 if layout.shift == 2 else 256
        y, u, v = (p.astype("<u2") * scale for p in (y, u, v))
    if layout.planes == 3:
        out = [y, u, v]
    else:
        uv = np.stack([u, v], axis=2).reshape(u.shape[0], -1)
        out = [y, uv]
    wide = layout.shift > 0
    return [pad(p, 6).view(np.uint8) if not wide else pad(p, 3).view(np.uint8) for p in out]


def centres(img):
    h, w = img.shape[:2]
    return [img[h // 4, w // 4], img[h // 4, 3 * w // 4], img[3 * h // 4, w // 4], img[3 * h // 4, 3 * w // 4]]


@pytest.mark.parametrize("name", list(LAYOUTS))
@pytest.mark.parametrize("space", ["bt601", "bt709", "bt2020"])
@pytest.mark.parametrize("full_range", [False, True])
def test_every_layout_gives_the_colours_back(name, space, full_range):
    rgb = rgb_picture()
    out = convert(LAYOUTS[name], planes_for(name, rgb, space, full_range), 64, 48, space=space, full_range=full_range)
    assert out.shape == (48, 64, 3) and out.dtype == np.uint8
    for got, want in zip(centres(out), BLOCKS):
        assert np.abs(got.astype(int) - np.array(want)).max() <= 4, (name, space, full_range, got, want)


def test_the_range_decides_the_levels():
    """The same planes, read as limited or as full range, give different pictures: the flag is used."""
    rgb = rgb_picture()
    planes = planes_for("Format_YUV420P", rgb, "bt709", False)
    limited = convert(LAYOUTS["Format_YUV420P"], planes, 64, 48, space="bt709", full_range=False)
    full = convert(LAYOUTS["Format_YUV420P"], planes, 64, 48, space="bt709", full_range=True)
    assert np.abs(limited.astype(int) - full.astype(int)).mean() > 5


def test_a_10_bit_picture_is_the_same_as_the_8_bit_one():
    rgb = rgb_picture()
    eight = convert(LAYOUTS["Format_YUV420P"], planes_for("Format_YUV420P", rgb, "bt709", False), 64, 48)
    ten = convert(LAYOUTS["Format_YUV420P10"], planes_for("Format_YUV420P10", rgb, "bt709", False), 64, 48)
    # (they differ by a level or two where colours meet: the 10-bit chroma is enlarged at full precision)
    assert np.abs(eight.astype(int) - ten.astype(int)).max() <= 4
    assert np.abs(eight.astype(int) - ten.astype(int)).mean() < 0.2


def test_the_colour_space_is_taken_from_the_frame_or_from_its_size():
    assert player.colour_space("ColorSpace_BT601", 1080) == "bt601"
    assert player.colour_space("ColorSpace_BT709", 480) == "bt709"
    assert player.colour_space("ColorSpace_BT2020", 480) == "bt2020"
    assert player.colour_space("ColorSpace_Undefined", 1080) == "bt709"   # HD from 720 lines up
    assert player.colour_space("ColorSpace_Undefined", 480) == "bt601"


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_rotation_turns_the_picture_once(rotation):
    rgb = rgb_picture(64, 32)
    planes = planes_for("Format_YUV420P", rgb, "bt709", True)
    out = convert(LAYOUTS["Format_YUV420P"], planes, 64, 32, space="bt709", full_range=True, rotation=rotation)
    plain = convert(LAYOUTS["Format_YUV420P"], planes, 64, 32, space="bt709", full_range=True)
    want = {0: plain, 90: np.rot90(plain, -1), 180: np.rot90(plain, 2), 270: np.rot90(plain, 1)}[rotation]
    assert out.shape == want.shape
    assert np.abs(out.astype(int) - want.astype(int)).max() <= 1
    if rotation in (90, 270):
        assert out.shape[:2] == (64, 32)  # a portrait picture now


def test_a_mirrored_frame_is_flipped_before_it_is_turned():
    rgb = rgb_picture(64, 32)
    planes = planes_for("Format_YUV420P", rgb, "bt709", True)
    kw = dict(space="bt709", full_range=True)
    plain = convert(LAYOUTS["Format_YUV420P"], planes, 64, 32, **kw)
    both = convert(LAYOUTS["Format_YUV420P"], planes, 64, 32, rotation=90, mirrored=True, **kw)
    assert np.abs(both.astype(int) - np.rot90(plain[:, ::-1], -1).astype(int)).max() <= 1


def test_fit_shrinks_before_converting_and_never_enlarges():
    rgb = rgb_picture(64, 48)
    planes = planes_for("Format_YUV420P", rgb, "bt709", False)
    small = convert(LAYOUTS["Format_YUV420P"], planes, 64, 48, fit=(32, 32))
    assert small.shape[:2] == (24, 32)
    assert convert(LAYOUTS["Format_YUV420P"], planes, 64, 48, fit=(1000, 1000)).shape[:2] == (48, 64)
    turned = convert(LAYOUTS["Format_YUV420P"], planes, 64, 48, rotation=90, fit=(30, 30))
    assert turned.shape[0] <= 30 and turned.shape[1] <= 30 and turned.shape[0] > turned.shape[1]  # portrait, in the box


def test_padding_at_the_end_of_each_row_is_not_part_of_the_picture():
    rgb = rgb_picture()
    out = convert(LAYOUTS["Format_YUV420P"], planes_for("Format_YUV420P", rgb, "bt709", True), 64, 48,
                  space="bt709", full_range=True)
    assert out.shape[1] == 64


# ---- the real player -----------------------------------------------------------------------------------------------
def clip(path, seconds=1.0, fps=20, size=(160, 120), shade=0):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert w.isOpened()
    for i in range(round(seconds * fps)):
        img = np.zeros((size[1], size[0], 3), np.uint8)
        img[:, :] = (40 + shade, 150, 230 - i)
        cv2.rectangle(img, (5 + i, 20), (40 + i, 70), (255, 255, 255), -1)
        w.write(img)
    w.release()
    return str(path)


@pytest.fixture
def media(qapp):
    if player.multimedia() is None:
        pytest.skip("Qt Multimedia is not available here")
    made = []

    def make(parent=None):
        p = player.Player(parent)
        p.set_muted(True)
        made.append(p)
        return p

    yield make
    for p in made:
        p.close()
    qapp.processEvents()


class Log:
    """What a player said, in order."""

    def __init__(self, p):
        self.frames, self.states, self.failures, self.durations, self.positions = [], [], [], [], []
        p.frame.connect(lambda load, img, ms: self.frames.append((load, img, ms)))
        p.state_changed.connect(lambda load, s: self.states.append((load, s)))
        p.failed.connect(lambda load, why: self.failures.append((load, why)))
        p.duration_changed.connect(lambda load, ms: self.durations.append((load, ms)))
        p.position_changed.connect(lambda load, ms: self.positions.append((load, ms)))


def test_a_video_shows_its_first_picture_and_does_not_play(qapp, media, tmp_path):
    p = media()
    log = Log(p)
    p.set_target_size(160, 120)
    p.load(clip(tmp_path / "a.mp4"), 1)
    _wait(qapp, lambda: log.frames and log.durations)
    assert log.frames[0][0] == 1 and not log.frames[0][1].isNull()
    assert log.durations[-1][1] in range(950, 1100)
    assert not p.playing() and ("playing" not in [s for _, s in log.states])


def test_playing_to_the_end_keeps_the_last_picture_and_play_starts_over(qapp, media, tmp_path):
    p = media()
    log = Log(p)
    p.set_target_size(160, 120)
    p.load(clip(tmp_path / "a.mp4", seconds=0.6), 1)
    _wait(qapp, lambda: log.frames)
    p.play()
    _wait(qapp, lambda: ("ended" in [s for _, s in log.states]))
    shown = len(log.frames)
    assert shown > 3 and not p.playing()
    assert all(not img.isNull() for _, img, _ in log.frames)  # the invalid frame at the end is never passed on
    p.play()  # at the end: from the start
    _wait(qapp, lambda: len(log.frames) > shown + 3)
    assert p.playing() or "ended" in [s for _, s in log.states][-2:]


def test_a_seek_while_paused_shows_the_frame_there(qapp, media, tmp_path):
    p = media()
    log = Log(p)
    p.set_target_size(160, 120)
    p.load(clip(tmp_path / "a.mp4", seconds=2.0), 1)
    _wait(qapp, lambda: log.frames and log.durations)
    before = len(log.frames)
    p.seek(1500)
    _wait(qapp, lambda: len(log.frames) > before and abs(log.frames[-1][2] - 1500) < 100)
    assert not p.playing()


def test_frames_of_the_video_before_never_reach_the_next(qapp, media, tmp_path):
    p = media()
    log = Log(p)
    p.set_target_size(160, 120)
    p.load(clip(tmp_path / "a.mp4", seconds=2.0), 1)
    p.play()
    _wait(qapp, lambda: len(log.frames) > 2)
    p.load(clip(tmp_path / "b.mp4", seconds=2.0, shade=60), 2)
    mark = len(log.frames)
    _wait(qapp, lambda: any(load == 2 for load, _, _ in log.frames[mark:]))
    for _ in range(20):  # let anything late arrive
        qapp.processEvents()
        time.sleep(0.01)
    assert {load for load, _, _ in log.frames[mark:]} == {2}
    assert {load for load, _ in log.states[mark:]} <= {1, 2}
    p.release()


def test_the_file_is_let_go_of_at_once(qapp, media, tmp_path):
    """Windows won't move or rename a file that is open: right after release() it must work."""
    p = media()
    log = Log(p)
    path = clip(tmp_path / "a.mp4", seconds=2.0)
    p.load(path, 1)
    p.play()
    _wait(qapp, lambda: len(log.frames) > 2)
    p.release()
    os.replace(path, tmp_path / "moved.mp4")
    assert (tmp_path / "moved.mp4").exists()
    p.load(str(tmp_path / "moved.mp4"), 2)   # and it can be loaded again
    _wait(qapp, lambda: any(load == 2 for load, _, _ in log.frames))


def test_a_file_that_is_not_a_video_fails_with_a_reason(qapp, media, tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"this is not a video" * 50)
    p = media()
    log = Log(p)
    p.load(str(bad), 7)
    _wait(qapp, lambda: log.failures)
    assert log.failures[0][0] == 7 and log.failures[0][1]
    assert not log.frames


def test_a_missing_file_fails_too(qapp, media, tmp_path):
    p = media()
    log = Log(p)
    p.load(str(tmp_path / "nothing.mp4"), 3)
    _wait(qapp, lambda: log.failures)
    assert log.failures[0][0] == 3


def test_volume_and_mute_are_kept_for_the_next_video(qapp, media, tmp_path):
    p = media()
    p.set_volume(0.4)
    p.set_muted(True)
    p.load(clip(tmp_path / "a.mp4"), 1)
    assert p.muted() and abs(p.volume() - 0.4) < 0.01
    p.set_muted(False)
    assert not p.muted()


def test_the_converter_drops_frames_instead_of_queueing_them(qapp, media, tmp_path):
    p = media()
    log = Log(p)
    p.set_target_size(160, 120)
    p.load(clip(tmp_path / "a.mp4", seconds=1.0, fps=30), 1)
    p.play()
    _wait(qapp, lambda: "ended" in [s for _, s in log.states])
    assert p.frames_out <= p.frames_in and p.frames_out > 0


def test_without_qt_multimedia_there_is_a_reason_instead_of_a_crash(qapp, monkeypatch):
    monkeypatch.setattr(player, "_mm", False)
    monkeypatch.setattr(player, "_mm_problem", "DLL load failed")
    with pytest.raises(player.PlayerUnavailable) as e:
        player.create_player()
    assert "DLL load failed" in str(e.value)


def test_the_self_test_passes_and_leaves_its_folder_as_it_was(qapp, tmp_path):
    if player.multimedia() is None:
        pytest.skip("Qt Multimedia is not available here")
    code = player.self_test(str(tmp_path))
    assert code == 0
    assert sorted(os.listdir(tmp_path)) == ["video-self-test.txt"]
    assert (tmp_path / "video-self-test.txt").read_text(encoding="utf-8").startswith("passed")


def test_the_self_test_never_touches_a_file_that_is_there(qapp, tmp_path, monkeypatch):
    mine = tmp_path / "rulz-selftest-clip.mp4"
    mine.write_bytes(b"mine")
    monkeypatch.setattr(player.cv2, "VideoWriter", lambda *a: (_ for _ in ()).throw(OSError("full")))
    assert player.self_test(str(tmp_path)) == 1
    assert mine.read_bytes() == b"mine"
    assert sorted(os.listdir(tmp_path)) == ["rulz-selftest-clip.mp4", "video-self-test.txt"]


def test_the_self_test_refuses_a_folder_that_is_not_there(tmp_path):
    assert player.self_test(str(tmp_path / "no such folder")) == 2
