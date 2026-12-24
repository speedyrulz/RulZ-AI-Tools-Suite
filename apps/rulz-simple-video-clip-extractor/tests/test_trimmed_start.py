"""Clips from a video whose start is hidden (trimmed on a phone, or cut without re-encoding): the frames before the
start are still in the file, and its edit list leaves them out. A re-encoded clip has to count from the first frame
that is shown, not from the hidden keyframe before it.

Run with:  python -m pytest tests   (from the app folder, inside its .venv).
CPU only: the NVENC encoder is swapped for ffv1, nothing here touches a GPU.
"""
import os
import struct
import subprocess

import numpy as np
import pytest

import test_reencode_seek
from test_core import APP  # noqa: F401  (sets up Qt, the settings file and sys.path)
from test_open_gop_cuts import KINDS, Source, _ffmpeg, hashes  # noqa: E402
from test_reencode_seek import (NVENC, cpu_encoder, end_of, indices, md5, piped_clip, reference_pngs,  # noqa: E402
                                run)

from simplecut.export import (ExportSettings, build_command, build_frames_command, reencode_input,  # noqa: E402
                              seek_keyframe)
from simplecut.probe import VideoInfo, have_ffmpeg  # noqa: E402

needs_ffmpeg = pytest.mark.skipif(not have_ffmpeg(), reason="ffmpeg/ffprobe not on PATH")
BEEP = 2.5      # seconds into the untrimmed video


def hide_start(path, frames, fps=30):
    """Move the start of every track's edit on by so many frames, as a phone does when it trims a video."""
    data = bytearray(open(path, "rb").read())
    movie = struct.unpack_from(">I", data, data.index(b"mvhd") + 16)[0]
    at = data.index(b"moov")
    while (at := data.find(b"trak", at + 1)) >= 0:
        scale = struct.unpack_from(">I", data, data.index(b"mdhd", at) + 16)[0]
        e = data.index(b"elst", at)
        n = struct.unpack_from(">I", data, e + 8)[0]
        last = e + 12 * n                            # (an entry before it only delays the track)
        dur, time = struct.unpack_from(">Ii", data, last)
        assert time >= 0
        struct.pack_into(">Ii", data, last, dur - frames * movie // fps, time + frames * scale // fps)
    with open(path, "wb") as f:
        f.write(data)


@pytest.fixture(scope="module")
def trimmed(tmp_path_factory):
    """trimmed(kind, hidden, ext): a video with sound (a beep at BEEP) whose first `hidden` frames aren't shown."""
    folder, made = tmp_path_factory.mktemp("trimmed"), {}
    encoders = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout

    def get(kind, hidden, ext="mp4") -> Source:
        if (kind, hidden, ext) not in made:
            encoder, args, _ = KINDS[kind]
            if f" {encoder} " not in encoders:
                pytest.skip(f"no {encoder} in this ffmpeg")
            path = str(folder / f"{kind}{hidden}.{ext}")
            _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=160x96:rate=30:duration=5", "-f", "lavfi", "-i",
                    f"aevalsrc='sin(6283*t)*between(t,{BEEP},{BEEP + 0.1})':s=48000:d=5", "-c:v", encoder, *args,
                    "-pix_fmt", "yuv420p", "-c:a", "aac", path)
            whole = Source(path)
            hide_start(path, hidden)
            src = made[kind, hidden, ext] = Source(path)
            assert [h for _, h in src.frames] == [h for _, h in whole.frames][hidden:]
            assert src.info.keyframes[0] < src.info.start_time - src.info.frame_duration / 2
            src.beep = BEEP - hidden / 30 + src.info.start_time
            src.reference = reference_pngs(src, folder / f"ref{len(made)}")
        return made[kind, hidden, ext]
    return get


def ins(src):
    """In on the first frame, the next ones, just before and on the first shown keyframe, and after it."""
    t = [x for x, _ in src.frames]
    k = next(k for k in src.info.keyframes if k > src.info.start_time + 0.02)
    on = min(range(len(t)), key=lambda i: abs(t[i] - k))
    return sorted({t[i] for i in (0, 1, 3, on - 1, on, on + 1, on + 7) if i >= 0})


CASES = [("closed", 5, "mp4"), ("closed", 23, "mov"), ("closed", 29, "mp4"), ("closed", 53, "mp4"),
         ("h264", 5, "mp4"), ("hevc", 5, "mp4"), ("hevc-many", 7, "mov")]
each = pytest.mark.parametrize("kind,hidden,ext", CASES, ids=[f"{k}-{n}-{e}" for k, n, e in CASES])


@needs_ffmpeg
@each
def test_every_kind_of_reencode_starts_on_in(trimmed, tmp_path, kind, hidden, ext):
    src = trimmed(kind, hidden, ext)
    for a in ins(src):
        b = end_of(src, a, 20)
        want = [src.frames[i][1] for i in indices(src, a, b)]
        assert len(want) == 20
        for s in (NVENC, ExportSettings(mode="nvenc", fps=None, audio="none")):
            out = tmp_path / "o.mkv"
            run(cpu_encoder(build_command(src.info, a, b, str(out), s), out))
            assert hashes(str(out)) == want, (a, s.audio)
        folder = tmp_path / f"{a:.4f}"
        folder.mkdir()
        run(build_frames_command(src.info, a, b, str(folder), "c", NVENC))
        assert [md5(str(folder / x)) for x in sorted(os.listdir(folder))] == \
            [src.reference[i] for i in indices(src, a, b)], a


def beep(path):
    pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", "1", "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    return np.flatnonzero(np.abs(np.frombuffer(pcm, "<f4")) > 0.3)[0] / 48000


def mp4_encoder(cmd, out):
    """cpu_encoder with a codec that every ffmpeg puts in an .mp4."""
    return ["libx264" if x == "ffv1" else x for x in cpu_encoder(cmd, out)]


@needs_ffmpeg
@each
def test_the_sound_and_the_repaired_picture_stay_in_step(trimmed, tmp_path, monkeypatch, kind, hidden, ext):
    """In an .mp4, which is what the app writes: ffmpeg 9 itself puts copied sound of such a video too early in an
    .mkv, by the hidden length."""
    monkeypatch.setattr(test_reencode_seek, "cpu_encoder", mp4_encoder)      # (for piped_clip)
    src = trimmed(kind, hidden, ext)
    for a in ins(src)[:4]:
        b = end_of(src, a, 80)
        out = tmp_path / "o.mp4"
        for make in (lambda: run(mp4_encoder(build_command(src.info, a, b, str(out), NVENC), out)),
                     lambda: piped_clip(src, a, b, out)):
            make()
            assert abs(beep(out) - (src.beep - a)) < 0.025, a
            assert len(hashes(str(out))) == len(indices(src, a, b))


@needs_ffmpeg
def test_other_rates_start_on_in_too(trimmed, tmp_path):
    src = trimmed("closed", 5)
    a = src.frames[0][0]
    out = tmp_path / "o.mkv"
    run(cpu_encoder(build_command(src.info, a, end_of(src, a, 30), str(out), ExportSettings(mode="nvenc")), out))
    got = hashes(str(out))
    assert got[0] == src.frames[0][1] and len(got) == 24


@needs_ffmpeg
def test_one_hidden_frame_in_a_fast_part_of_an_uneven_video(tmp_path):
    """(phones record at uneven rates: a frame there is much shorter than the average one)"""
    path = str(tmp_path / "v.mp4")
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=160x96:rate=60:duration=2", "-vf",
            "setpts='if(lt(N,60),N/60,1+(N-60)/10)/TB'", "-frames:v", "100", "-fps_mode", "vfr", "-c:v", "libx264",
            "-g", "250", "-pix_fmt", "yuv420p", path)
    hide_start(path, 1, 60)
    src = Source(path)
    a, b = src.frames[0][0], src.frames[10][0]
    assert src.info.start_time - src.info.keyframes[0] < src.info.frame_duration / 2
    out = tmp_path / "png"
    out.mkdir()
    run(build_frames_command(src.info, a, b, str(out), "c", NVENC))
    assert [md5(str(out / x)) for x in sorted(os.listdir(out))] == reference_pngs(src, tmp_path / "ref")[:10]


def test_only_a_hidden_keyframe_is_passed_over():
    def info(container, keyframes):
        return VideoInfo(path="v", container=container, codec="h264", fps=30.0, duration=10.0, start_time=0.0,
                         keyframes=keyframes)
    mp4 = "mov,mp4,m4a,3gp,3g2,mj2"
    assert seek_keyframe(info(mp4, [-0.5, 0.5]), 0.3) == 0.0 and seek_keyframe(info(mp4, [-0.5, 0.5]), 0.6) == 0.5
    assert reencode_input(info(mp4, [-0.5, 0.5]), 0.3) == ["-ss", "0.000000"]
    assert seek_keyframe(info(mp4, [-0.01, 0.5]), 0.3) == -0.01          # (rounding: the first frame itself)
    assert seek_keyframe(info("mpegts", [-0.5, 0.5]), 0.3) == -0.5       # (no edit lists: its frames are shown)
