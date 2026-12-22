"""Export faults found in the second audit of December 2026: clips that ended with the Out frame, WMV cuts
that started a GOP early, H.264 AVIs a frame late, output types ffmpeg refused, an export that never ended.

Run with:  python -m pytest tests   (from the app folder, inside its .venv).
CPU only: the NVENC encoder is swapped for ffv1 (test_reencode_seek.cpu_encoder).
"""
import os
import subprocess

import av
import numpy as np
import pytest

from test_core import _run_job  # (sets up Qt, the settings file and sys.path)
from test_open_gop_cuts import Source, _ffmpeg, hashes  # noqa: E402
from test_reencode_seek import RISE, before_input, cpu_encoder, piped_clip, pitch, run  # noqa: E402

from simplecut.export import (ExportJob, ExportSettings, build_command, build_frames_command,  # noqa: E402
                              build_piped_commands, default_output_path, lossless_end_ok, lossless_start_ok,
                              end_keyframe, parse_fps, reencode_input)
from simplecut.probe import VideoInfo, have_ffmpeg, probe  # noqa: E402

pytestmark = pytest.mark.skipif(not have_ffmpeg(), reason="ffmpeg/ffprobe not on PATH")

LOSSLESS = ExportSettings(mode="lossless")
NVENC = ExportSettings(mode="nvenc", fps=None)
SILENT = ExportSettings(mode="nvenc", fps=None, audio="none")
SIZE = (160, 96)
MP4 = "mov,mp4,m4a,3gp,3g2,mj2"


def make(path, rate, frames, *codec, sound=()):
    """A test video, with rising sound when `sound` names its encoder."""
    seconds = frames / rate if isinstance(rate, int) else frames / 30
    rise = ["-f", "lavfi", "-i", f"{RISE}:d={seconds}"] if sound else []
    _ffmpeg("-f", "lavfi", "-i", f"testsrc2=size=160x96:rate={rate}", *rise, "-frames:v", str(frames),
            *codec, "-pix_fmt", "yuv420p", *(["-c:a", *sound] if sound else []), str(path))
    return Source(str(path))


def keys(src):
    """The numbers of the keyframes."""
    return [i for i, (t, _) in enumerate(src.frames) if src.info.is_keyframe_time(t)]


def pictures(src, a, b):
    return [h for _, h in src.frames[a:b]]


def recode(src, a, b, out, s=NVENC):
    """The clip of frames a to b (b excluded) by the plain re-encode command."""
    end = src.frames[b][0] if b < len(src.frames) else src.info.end_time
    run(cpu_encoder(build_command(src.info, src.frames[a][0], end, str(out), s), out))
    return hashes(str(out))


# ------------------------------------------------------------------ lossless cuts
@pytest.mark.parametrize("container,ext", [(MP4, "mp4"), ("mpegts", "ts")])
def test_rounded_times_never_reach_the_out_keyframe(container, ext):
    """-ss and -t have 6 decimals; together they could end just past the Out keyframe."""
    for num, den in ((30000, 1001), (24000, 1001), (60, 1), (24, 1)):
        kfs = [round(i * den / num, 6) for i in range(0, 200, 5)]
        info = VideoInfo(path=f"in.{ext}", fps=num / den, duration=200 * den / num, container=container, keyframes=kfs,
                         keyframe_dts={k: k for k in kfs}, has_b_frames=0)
        for i, a in enumerate(kfs[1:20], 1):
            for b in kfs[i + 1:]:
                cmd = build_command(info, a, b, f"o.{ext}", LOSSLESS)
                end = float(cmd[cmd.index("-ss") + 1]) + float(cmd[cmd.index("-t") + 1])
                assert b - 1e-5 < end < b - 2e-6, (num, a, b)


def test_with_a_variable_rate_an_out_just_before_a_keyframe_is_not_on_it():
    """Average 30 fps, but frames only 10 ms apart before the keyframe at 2.0."""
    info = VideoInfo(path="in.mp4", fps=30.0, duration=10.0, container=MP4, keyframes=[0.0, 2.0, 4.0], min_gap=0.010)
    assert end_keyframe(info, 1.990) is None and not lossless_end_ok(info, 1.990)      # (would keep that frame)
    assert end_keyframe(info, 2.0) == end_keyframe(info, 1.999) == 2.0
    info.min_gap = None
    assert end_keyframe(info, 1.990) == 2.0


def test_lossless_cuts_of_a_mov_end_before_out(tmp_path):
    src, out = make(tmp_path / "in.mov", 24, 80, "-c:v", "libx264", "-g", "5"), tmp_path / "o.mov"
    at = keys(src)
    for n, a in enumerate(at[1:6], 1):
        for b in at[n + 1:]:
            run(build_command(src.info, src.frames[a][0], src.frames[b][0], str(out), LOSSLESS))
            assert hashes(str(out)) == pictures(src, a, b), (a, b)


@pytest.mark.parametrize("name,codec,sound", [
    ("in.wmv", ["-c:v", "wmv2", "-b:v", "2M"], ["wmav2", "-b:a", "192k"]),
    ("silent.wmv", ["-c:v", "wmv2", "-b:v", "2M"], ()),
    ("in.asf", ["-c:v", "libx264", "-bf", "0"], ["wmav2", "-b:a", "192k"]),
    ("in.ogv", ["-c:v", "libtheora", "-q:v", "8"], ["libvorbis", "-b:a", "128k"]),
])
def test_wmv_and_ogv_cuts_start_at_in(tmp_path, name, codec, sound):
    encoders = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    for enc in (codec[1], *sound[:1]):
        if f" {enc} " not in encoders:
            pytest.skip(f"no {enc} in this ffmpeg")
    src, out = make(tmp_path / name, 30, 96, *codec, "-g", "16", sound=sound), tmp_path / f"o_{name}"
    at = keys(src)
    assert len(at) >= 5
    for a, b in ((0, at[2]), (at[1], at[2]), (at[1], at[4]), (at[3], at[4]), (at[2], len(src.frames))):
        start = src.frames[a][0]
        end = src.frames[b][0] if b < len(src.frames) else src.info.end_time
        assert lossless_start_ok(src.info, start) and lossless_end_ok(src.info, end)
        run(build_command(src.info, start, end, str(out), LOSSLESS))
        assert hashes(str(out)) == pictures(src, a, b), (a, b)
    if name == "in.wmv":            # the sound is still the one that goes with the picture
        a, b = at[1], at[5]
        run(build_command(src.info, src.frames[a][0], src.frames[b][0], str(out), LOSSLESS))
        cut = Source(str(out))
        want = pitch(src.path, src.frames[a + 30][0] - src.info.fmt_start_time)
        assert pitch(out, cut.frames[30][0] - cut.info.fmt_start_time) == pytest.approx(want, abs=15)


def test_an_asf_with_b_frames_is_only_cut_losslessly_from_its_first_frame():
    info = VideoInfo(path="in.wmv", container="asf", codec="h264", has_b_frames=2, duration=10.0, keyframes=[0.0, 2.0])
    assert lossless_start_ok(info, 0.0) and not lossless_start_ok(info, 2.0)
    info.has_b_frames = 0
    assert lossless_start_ok(info, 2.0)


@pytest.mark.parametrize("ext,fmt,codec", [
    ("m4v", "mp4", ["-c:v", "libx264", "-c:a", "libopus"]), ("tp", "mpegts", ["-c:v", "libx264", "-c:a", "aac"]),
    ("trp", "mpegts", ["-c:v", "libx264", "-c:a", "aac"]), ("divx", "avi", ["-c:v", "mpeg4", "-c:a", "mp2"]),
    ("qt", "mov", ["-c:v", "libx264", "-c:a", "aac"]), ("mpe", "vob", ["-c:v", "mpeg2video", "-c:a", "mp2"]),
    ("mod", "vob", ["-c:v", "mpeg2video", "-c:a", "ac3"]), ("m2p", "vob", ["-c:v", "mpeg2video", "-c:a", "mp2"]),
    ("mk3d", "matroska", ["-c:v", "libx264", "-c:a", "aac"]),
])
def test_the_suggested_lossless_name_can_be_written(tmp_path, ext, fmt, codec):
    path = str(tmp_path / f"in.{ext}")
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=160x96:rate=25:duration=2", "-f", "lavfi", "-i",
            "sine=duration=2:sample_rate=48000", *codec, "-g", "10", "-bf", "0", "-pix_fmt", "yuv420p", "-f", fmt, path)
    info = probe(path)
    a, b = info.keyframes[1], info.keyframes[3]
    out = default_output_path(info, a, b, "lossless")
    assert out.endswith("." + ext)
    cmd = build_command(info, a, b, out, LOSSLESS)
    assert cmd[-1] == os.path.abspath(out)
    run(cmd)
    assert len(hashes(out)) == 20


def test_common_output_types_are_left_to_ffmpeg():
    info = VideoInfo(path="in.mp4", container=MP4, duration=10.0, keyframes=[0.0, 2.0])
    for ext in ("mp4", "mov", "mkv", "webm", "ts", "m2ts", "avi", "mpg", "vob", "flv", "wmv", "3gp"):
        assert "-f" not in build_command(info, 0.0, 2.0, f"o.{ext}", LOSSLESS)


# ------------------------------------------------------------------ re-encodes
@pytest.mark.parametrize("rate,fps", [(30, "24"), (25, "24"), (25, "60")])
def test_a_rate_change_never_shows_the_out_frame(tmp_path, rate, fps):
    src = make(tmp_path / "in.mp4", rate, 90, "-c:v", "libx264", "-g", "30")
    number = {h: i for i, (_, h) in enumerate(src.frames)}
    s = ExportSettings(mode="nvenc", fps=fps, audio="none")
    for a in (0, 16, 35):
        for b in (61, 63, 66, 68):
            t, u = src.frames[a][0], src.frames[b][0]
            for got in (recode(src, a, b, tmp_path / "o.mkv", s),
                        [None] * len(hashes(piped_clip(src, t, u, tmp_path / "p.mkv", s)))):
                assert abs(len(got) - (u - t) * float(fps)) <= 1, (a, b, len(got))
                if got[0] is not None:
                    shown = [number[h] for h in got]
                    assert b - 2 <= shown[-1] < b and shown[0] <= a + 1, (a, b, shown[-1])


def test_the_piped_route_never_sends_the_out_frame(tmp_path):
    src = make(tmp_path / "in.mp4", 30, 90, "-c:v", "libx264", "-g", "30")
    size = SIZE[0] * SIZE[1] * 3

    def sent(a, b, fps):
        s = ExportSettings(mode="nvenc", fps=fps)
        cmd = build_piped_commands(src.info, src.frames[a][0], src.frames[b][0], "o.mp4", s, 0, False, SIZE, SIZE)[1][0]
        raw = run(cmd).stdout
        return [raw[i:i + size] for i in range(0, len(raw), size)]

    every = sent(0, 89, None)
    assert len(every) == 89
    for a in (0, 16, 35):
        for b in (61, 63, 66, 68):
            assert every.index(sent(a, b, "24")[-1]) < b, (a, b)


@pytest.mark.parametrize("ext", ["avi", "asf"])
@pytest.mark.parametrize("sound", [(), ("libmp3lame", "-b:a", "192k"), ("ac3", "-b:a", "192k")])
def test_an_h264_avi_or_asf_without_b_frames_gives_the_marked_frames(tmp_path, sound, ext):
    src = make(tmp_path / f"in.{ext}", 25, 75, "-c:v", "libx264", "-g", "25", "-bf", "0", sound=sound)
    assert not src.info.has_b_frames
    for a, b in ((0, 10), (3, 12), (20, 30), (25, 50), (40, 60)):
        assert recode(src, a, b, tmp_path / "o.mkv") == pictures(src, a, b), (a, b)
        t, u = src.frames[a][0], src.frames[b][0]
        folder = tmp_path / f"png{a}"
        folder.mkdir()
        run(build_frames_command(src.info, t, u, str(folder), "c", NVENC))
        assert len(os.listdir(folder)) == b - a
        assert len(hashes(piped_clip(src, t, u, tmp_path / "p.mkv"))) == b - a
    # An export without In starts at start_time, a frame before the first frame's made-up time.
    assert src.info.start_time < src.frames[0][0]
    run(cpu_encoder(build_command(src.info, src.info.start_time, src.frames[10][0], str(tmp_path / "o.mkv"), NVENC),
                    tmp_path / "o.mkv"))
    assert hashes(str(tmp_path / "o.mkv")) == pictures(src, 0, 10)
    if sound and (ext, sound[0]) != ("avi", "libmp3lame"):     # with the sound of that moment (AVI times MP3 by the packet)
        first = src.info.keyframe_dts[src.info.keyframes[0]]     # (where the picture really starts in the file)
        for a in (0, 5, 30):
            want = pitch(src.path, first + a / 25 + 0.5)
            recode(src, a, a + 30, tmp_path / "o.mkv")
            piped_clip(src, src.frames[a][0], src.frames[a + 30][0], tmp_path / "p.mkv")
            for name in ("o.mkv", "p.mkv"):
                assert pitch(tmp_path / name, 0.5) == pytest.approx(want, abs=15), (a, name)      # (15 ms)


def test_only_such_an_avi_gets_made_up_times():
    def options(**kw):
        return reencode_input(VideoInfo(**{**dict(path="in.avi", container="avi", codec="h264", duration=10.0,
                                                  keyframes=[0.0, 2.0]), **kw}), 3.0)
    assert options()[:2] == options(codec="hevc")[:2] == ["-fflags", "+genpts"]
    assert options(container="asf")[:2] == ["-fflags", "+genpts"]
    for other in (dict(codec="mpeg4"), dict(has_b_frames=2), dict(container=MP4), dict(container="asf", codec="wmv2")):
        assert "-fflags" not in options(**other)


@pytest.mark.parametrize("flags", [["-display_hflip"], ["-display_vflip"], ["-display_rotation", "90", "-display_hflip"]])
def test_a_mirrored_source_is_exported_as_the_preview_shows_it(tmp_path, flags):
    """The preview turns the picture by info.rotation."""
    def first(path):
        with av.open(str(path)) as c:
            return next(c.decode(video=0)).to_ndarray(format="gray")

    plain, path, out = str(tmp_path / "plain.mp4"), str(tmp_path / "in.mp4"), tmp_path / "o.mkv"
    _ffmpeg("-f", "lavfi", "-i", "testsrc=size=160x96:rate=30:duration=1", "-c:v", "libx264", "-pix_fmt", "yuv420p", plain)
    _ffmpeg(*flags, "-i", plain, "-c", "copy", path)
    info = probe(path)
    assert info.mirrored
    want = np.rot90(first(path), -(info.rotation // 90))
    run(cpu_encoder(build_command(info, 0.0, 0.5, str(out), NVENC), out))
    run(build_frames_command(info, 0.0, 0.1, str(tmp_path), "c", NVENC))
    size = (want.shape[1], want.shape[0])
    dec = build_piped_commands(info, 0.0, 0.1, "o.mp4", NVENC, 0, False, size, size, yuv=True)[1][0]
    raw = np.frombuffer(run(dec).stdout[:size[0] * size[1]], np.uint8).reshape(want.shape)
    for got in (first(out), first(tmp_path / "c_f000000.png"), raw):
        # (not compared value by value: the grey here is full range, the raw frames are not)
        assert got.shape == want.shape and np.corrcoef(got.ravel(), want.ravel())[0, 1] > 0.98
    assert not probe(str(out)).rotation and not probe(str(out)).mirrored


def test_mp3_that_mp4_cannot_hold_becomes_aac(tmp_path):
    path, out = str(tmp_path / "in.avi"), str(tmp_path / "o.mp4")
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=160x96:rate=25:duration=1", "-f", "lavfi", "-i",
            "sine=duration=1:sample_rate=11025", "-c:v", "mpeg4", "-c:a", "libmp3lame", path)
    info = probe(path)
    assert info.audio_codec == "mp3" and info.audio_rate == 11025
    cmd = build_command(info, 0.0, 1.0, out, NVENC)
    i, j = cmd.index("-c:v"), cmd.index("-g") + 2
    run(cmd[:i] + ["-c:v", "libx264", "-pix_fmt", "yuv420p"] + cmd[j:])
    assert probe(out).audio_codec == "aac"
    for codec, rate, want in (("mp3", 8000, "aac"), ("mp3", 12000, "aac"), ("mp3", 16000, "copy"), ("mp3", 0, "copy"),
                              ("aac", 8000, "copy"), ("vorbis", 48000, "aac")):
        info.audio_codec, info.audio_rate = codec, rate
        for cmd in (build_command(info, 0.0, 1.0, out, NVENC),
                    build_piped_commands(info, 0.0, 1.0, out, NVENC, 0, False, SIZE, SIZE)[1][1]):
            assert cmd[cmd.index("-c:a") + 1] == want, (codec, rate)


# ------------------------------------------------------------------ frame rates and the job
def test_typed_frame_rates():
    for text, want in (("24000 / 1001", "24000/1001"), ("24000/ 1001 fps", "24000/1001"), ("30 fps", "30"),
                       ("23.976", "23.976"), ("60/1", "60/1"), ("29.97 (30000/1001)", "30000/1001"), ("", None)):
        assert parse_fps(text) == want
    for text in ("0/1", "0 / 1", "24/0", "nan", "inf", "-inf", "1e999", "0", "-5", "x", "/"):
        with pytest.raises(ValueError, match="Bad frame rate"):
            parse_fps(text)


def test_a_program_that_cannot_start_ends_the_job(tmp_path):
    missing = str(tmp_path / "no-ffmpeg.exe")
    job = ExportJob([[missing, "1"], [missing, "2"]], 1.0)
    got = _run_job(job, timeout=5)
    assert len(got) == 1 and got[0][0] is False and "Could not start" in got[0][1]
    assert "GPU-decoding" not in got[0][1]           # (no second attempt was made)


def test_cancel_ends_a_job_whose_process_is_gone():
    job, got = ExportJob(["x"], 1.0), []
    job.finished.connect(lambda ok, log: got.append(ok))
    job.cancel()
    assert not got                                   # (not started: nobody waits for it)
    job._started = True
    job.cancel()
    job.cancel()
    assert got == [False] and job.done
