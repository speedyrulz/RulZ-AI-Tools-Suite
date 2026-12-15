"""Re-encoded clips (PNG frames, the plain re-encode, the piped distortion repair route) hold exactly the
frames from In to Out, also where a demuxer's input seek lands late: MPEG-TS with a lot of frame
reordering, and a clip in the first GOP of FLV and AVI; or where ffmpeg shifts the rest (.mpg with sound).

Run with:  python -m pytest tests   (from the app folder, inside its .venv).
CPU only: the NVENC encoder is swapped for ffv1, nothing here touches a GPU.
"""
import hashlib
import os
import struct
import subprocess
import time

import av
import pytest

from test_core import APP  # noqa: F401  (sets up Qt, the settings file and sys.path)
from test_open_gop_cuts import KINDS, Source, _ffmpeg, _read, frames, hashes  # noqa: E402

from simplecut import export, probe as probemod  # noqa: E402
from simplecut.export import (ExportSettings, build_command, build_frames_command,  # noqa: E402
                              build_piped_commands, frames_filters, frames_settings, reencode_input)
from simplecut.probe import VideoInfo, have_ffmpeg, probe, probe_streams, scan_keyframes  # noqa: E402

pytestmark = pytest.mark.skipif(not have_ffmpeg(), reason="ffmpeg/ffprobe not on PATH")

NVENC = ExportSettings(mode="nvenc", fps=None)
SIZE = (160, 96)
# (kind, container) of the files the clips are cut from
CASES = [("hevc-many", "ts"), ("h264", "ts"), ("closed", "flv"), ("mpeg2", "mpg"),
         ("closed", "mp4"), ("closed", "mkv")]
CASE_IDS = [f"{k}-{e}" for k, e in CASES]


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    folder, made = tmp_path_factory.mktemp("reenc"), {}
    encoders = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout

    def get(kind, ext) -> Source:
        if (kind, ext) not in made:
            encoder, args, seconds = KINDS[kind]
            if f" {encoder} " not in encoders:
                pytest.skip(f"no {encoder} in this ffmpeg")
            path = str(folder / f"{kind}.{ext}")
            _ffmpeg("-f", "lavfi", "-i", f"testsrc2=size=160x96:rate=30:duration={seconds}",
                    "-f", "lavfi", "-i", f"sine=duration={seconds}", "-c:v", encoder, *args,
                    "-pix_fmt", "yuv420p", "-c:a", {"mpg": "mp2", "vob": "ac3"}.get(ext, "aac"), path)
            src = Source(path)
            src.reference = reference_pngs(src, folder / f"ref_{kind}_{ext}")
            made[kind, ext] = src
        return made[kind, ext]
    return get


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def reference_pngs(src, folder):
    """Every frame of the file as the PNG command writes it, decoded from the start with no seek at all:
    the md5 of each picture, in the order shown."""
    os.makedirs(folder)
    s = frames_settings(NVENC)
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", src.path, "-map", "0:v:0", "-an",
                        "-vf", ",".join(frames_filters(src.info, s)), "-fps_mode", "passthrough",
                        "-c:v", "png", str(folder / "f%06d.png")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-500:]
    names = sorted(os.listdir(folder))
    assert len(names) == len(src.frames)
    return [md5(str(folder / n)) for n in names]


def indices(src, a, b):
    """Positions in the file of the frames shown from a to b (b excluded)."""
    return [i for i, (t, _) in enumerate(src.frames) if a - 0.001 <= t < b - 0.001]


def starts(src):
    """(label, In) from decoded frames (never from the keyframe list: a frame's own time differs from
    the scan's in the last decimals), for a clip starting at the first frame, one in, on a later keyframe,
    one frame before and after it, and mid-GOP."""
    t = [x for x, _ in src.frames]
    kfs = src.info.keyframes
    on = min(range(len(t)), key=lambda i: abs(t[i] - kfs[2]))     # a later keyframe, as a frame
    assert abs(t[on] - kfs[2]) < 1e-3
    return [("first", t[0]), ("second", t[1]), ("keyframe", t[on]), ("before", t[on - 1]),
            ("after", t[on + 1]), ("mid", t[on - 9])]


def end_of(src, a, n):
    """Out, n frames after In (the frame after the last one when the file ends first)."""
    t = [x for x, _ in src.frames]
    i = min(range(len(t)), key=lambda j: abs(t[j] - a))
    return t[i + n] if i + n < len(t) else t[-1] + src.info.frame_duration


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, **kw)
    assert r.returncode == 0, (r.stderr or b"")[-600:]
    return r


def cpu_encoder(cmd, out):
    """The re-encode command with NVENC swapped for lossless ffv1 into .mkv (what CI's ffmpeg can run)."""
    i, j = cmd.index("-c:v"), cmd.index("-g") + 2
    if cmd[j:j + 2] == ["-tag:v", "hvc1"]:
        j += 2
    cmd = cmd[:i] + ["-c:v", "ffv1", "-pix_fmt", "yuv420p"] + cmd[j:]
    k = cmd.index("-movflags")
    del cmd[k:k + 2]
    cmd[-1] = str(out)
    return cmd


# ------------------------------------------------------------------ PNG frames, run for real
@pytest.mark.parametrize("kind,ext", CASES, ids=CASE_IDS)
def test_png_frames_hold_every_frame_from_in_to_out(source, tmp_path, kind, ext):
    src = source(kind, ext)
    for label, a in starts(src):
        for n in (8, 40):
            b = end_of(src, a, n)
            folder = tmp_path / f"{label}{n}"
            folder.mkdir()
            run(build_frames_command(src.info, a, b, str(folder), "c", NVENC))
            got = [md5(str(folder / x)) for x in sorted(os.listdir(folder))]
            want = [src.reference[i] for i in indices(src, a, b)]
            assert len(want) == min(n, len(src.frames) - indices(src, a, 99)[0])
            assert got == want, (label, n, len(got), len(want))


# ------------------------------------------------------------------ the piped decoder
@pytest.mark.parametrize("kind,ext", CASES[:4], ids=CASE_IDS[:4])
def test_the_piped_decoder_sends_every_frame_from_in_to_out(source, kind, ext):
    src = source(kind, ext)
    ref = None
    for label, a in starts(src):
        b = end_of(src, a, 20)
        dec = build_piped_commands(src.info, a, b, "o.mkv", NVENC, 0, False, SIZE, SIZE)[1][0]
        raw = run(dec).stdout
        size = SIZE[0] * SIZE[1] * 3
        pics = [raw[i:i + size] for i in range(0, len(raw), size)]
        want = indices(src, a, b)
        assert len(raw) % size == 0 and len(pics) == len(want), (label, len(pics), len(want))
        if ref is None:       # every picture of the file in the decoder's own RGB, from the start
            whole = build_piped_commands(src.info, src.frames[0][0], src.info.end_time + 1, "o.mkv", NVENC,
                                         0, False, SIZE, SIZE)[1][0]
            data = run(whole).stdout
            ref = [data[i:i + size] for i in range(0, len(data), size)]
            assert len(ref) == len(src.frames)
        assert pics[0] == ref[want[0]] and pics[-1] == ref[want[-1]], label


# ------------------------------------------------------------------ the plain re-encode
def clip_streams(path):
    """(first video pts, video length, first audio pts, audio length) in seconds."""
    out = []
    with av.open(path) as c:
        pk = {0: [], 1: []}
        for p in c.demux():
            if p.pts is not None:
                pk[p.stream.index].append((p.pts * float(p.stream.time_base), (p.pts + (p.duration or 0)) * float(p.stream.time_base)))
        for i in (c.streams.video[0].index, c.streams.audio[0].index):
            first = min(x for x, _ in pk[i])
            out += [first, max(y for _, y in pk[i]) - first]
    return out


@pytest.mark.parametrize("kind,ext", CASES[:4], ids=CASE_IDS[:4])
def test_the_reencode_holds_every_frame_and_its_sound(source, tmp_path, kind, ext):
    src = source(kind, ext)
    for label, a in starts(src):
        b = end_of(src, a, 30)
        out = tmp_path / f"{label}.mkv"
        run(cpu_encoder(build_command(src.info, a, b, str(out), NVENC), out))
        want = [h for i, (t, h) in enumerate(src.frames) if i in indices(src, a, b)]
        assert hashes(str(out)) == want, label
        v0, vlen, a0, alen = clip_streams(str(out))
        assert abs(a0) < 0.026 and abs(v0) < 0.001, (label, v0, a0)       # (within one AAC frame)
        assert abs(alen - (b - a)) < 0.05, (label, alen, b - a)


@pytest.mark.parametrize("kind,ext", [("hevc-many", "ts"), ("h264", "ts"), ("closed", "flv"), ("mpeg2", "mpg")])
def test_the_reencode_without_sound_holds_every_frame(source, tmp_path, kind, ext):
    """The sound starts before the picture in these files, and a command that reads only the picture can
    count time from a different start."""
    src = source(kind, ext)
    assert src.info.start_time > src.info.fmt_start_time
    for label, a in starts(src):
        b = end_of(src, a, 20)
        out = tmp_path / f"{label}.mkv"
        run(cpu_encoder(build_command(src.info, a, b, str(out), ExportSettings(mode="nvenc", fps=None, audio="none")), out))
        assert hashes(str(out)) == [src.frames[i][1] for i in indices(src, a, b)], label


def fps24(src, a, out):
    cmd = build_command(src.info, a, end_of(src, a, 30), str(out), ExportSettings(mode="nvenc"))
    run(cpu_encoder(cmd, out))
    return hashes(str(out))


@pytest.mark.parametrize("kind,ext", CASES[:4], ids=CASE_IDS[:4])
def test_at_24_fps_the_in_frame_comes_first_from_the_first_frame_and_a_keyframe(source, tmp_path, kind, ext):
    src = source(kind, ext)
    for label, a in starts(src)[:1] + starts(src)[2:3]:
        first = src.frames[indices(src, a, 99)[0]][1]
        assert fps24(src, a, tmp_path / f"{label}.mkv")[0] == first, label


@pytest.mark.parametrize("kind,ext", [("hevc-many", "ts"), ("closed", "ts"), ("closed", "flv")])
def test_a_ts_or_flv_clip_picks_the_same_frames_as_the_same_video_in_mp4(source, tmp_path, kind, ext):
    mp4 = source(kind, "mp4")
    other = str(tmp_path / f"same.{ext}")
    _ffmpeg("-i", mp4.path, "-c", "copy", other)
    src = Source(other)
    assert [h for _, h in src.frames] == [h for _, h in mp4.frames]
    for (label, a), (_, a_mp4) in zip(starts(src), starts(mp4)):
        if label in ("before", "after") and ext == "flv":
            continue      # (FLV stores whole milliseconds: a frame halfway between two output frames can round either way)
        assert fps24(src, a, tmp_path / "o1.mkv") == fps24(mp4, a_mp4, tmp_path / "o2.mkv"), label


def piped_clip(src, a, b, out, s=NVENC):
    """The piped pair run for real: raw frames from the decoder straight into the (CPU) encoder."""
    dec, enc = build_piped_commands(src.info, a, b, "o.mkv", s, 0, False, SIZE, SIZE)[1]
    d = subprocess.Popen(dec, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    e = subprocess.run(cpu_encoder(enc, out), stdin=d.stdout, capture_output=True)
    d.stdout.close()
    assert d.wait() == 0 and e.returncode == 0, e.stderr[-600:]
    return str(out)


@pytest.mark.parametrize("kind,ext", CASES[:4], ids=CASE_IDS[:4])
def test_the_piped_sound_stays_with_the_picture(source, tmp_path, kind, ext):
    src = source(kind, ext)
    for label, a in starts(src)[1:4]:
        b = end_of(src, a, 30)
        out = piped_clip(src, a, b, tmp_path / f"{label}.mkv")
        v0, vlen, a0, alen = clip_streams(str(out))
        assert abs(v0 - a0) < 0.026 and abs(a0) < 0.026, (label, v0, a0)
        assert abs(vlen - alen) < 0.05 and abs(alen - (b - a)) < 0.05, (label, vlen, alen, b - a)
        assert len(hashes(str(out))) == len(indices(src, a, b))


@pytest.mark.parametrize("rate", [5, 10])
def test_a_slow_ts_without_sound_keeps_its_first_gop(tmp_path, rate):
    """At a low frame rate even -ss 0 aims past the first keyframe's dts."""
    path = str(tmp_path / "slow.ts")
    _ffmpeg("-f", "lavfi", "-i", f"testsrc2=size=160x96:rate={rate}:duration={40 / rate}", "-c:v", "libx264", "-g", "10",
            "-bf", "3", "-x264-params", "b-adapt=0:scenecut=0", "-pix_fmt", "yuv420p", path)
    src = Source(path)
    assert not src.info.has_audio
    for i in (0, 1, 5, 10, 13):
        a, b = src.frames[i][0], src.frames[i + 6][0]
        out = tmp_path / "o.mkv"
        run(cpu_encoder(build_command(src.info, a, b, str(out), NVENC), out))
        assert hashes(str(out)) == [h for _, h in src.frames[i:i + 6]], i


def pitch(path, at):
    """The pitch (Hz) of the sound around `at` seconds into a clip, from its zero crossings."""
    raw = run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-af",
               "aresample=async=1:first_pts=0", "-ac", "1", "-ar", "48000", "-f", "s16le", "pipe:1"]).stdout
    pcm = struct.unpack(f"<{len(raw) // 2}h", raw)
    i, n = int((at - 0.1) * 48000), 9600
    part = pcm[i:i + n]
    assert len(part) == n
    ups = [j + x / (x - y) for j, (x, y) in enumerate(zip(part, part[1:])) if x < 0 <= y]
    return (len(ups) - 1) * 48000 / (ups[-1] - ups[0])


RISE = "aevalsrc='0.5*sin(2*PI*(1000*t+500*t*t))':s=48000"       # (the pitch rises by 1000 Hz a second)


@pytest.mark.parametrize("ext,audio", [("ts", "copy"), ("ts", "aac"), ("flv", "copy"), ("flv", "aac"), ("mpg", "aac"), ("vob", "copy")])
def test_the_sound_is_the_one_heard_at_that_moment(tmp_path, ext, audio):
    """The sound's own pitch tells which moment it is from."""
    path = str(tmp_path / f"rise.{ext}")
    if ext in ("mpg", "vob"):
        codecs = ["-c:v", "mpeg2video", "-g", "15", "-bf", "2", "-q:v", "3", "-c:a", "mp2" if ext == "mpg" else "ac3"]
    else:
        codecs = ["-c:v", "libx264", "-g", "24", "-bf", "3", "-x264-params", "open-gop=1:b-adapt=0:scenecut=0", "-c:a", "aac"]
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=160x96:rate=30:duration=4", "-f", "lavfi", "-i", RISE + ":d=4",
            *codecs, "-pix_fmt", "yuv420p", "-b:a", "192k", path)
    src, s = Source(path), ExportSettings(mode="nvenc", fps=None, audio=audio)
    for i in (0, 5, 15, 24, 31, 50, 70):
        a, b = src.frames[i][0], src.frames[i + 30][0]
        want = pitch(path, a - src.info.fmt_start_time + 0.5)
        out = tmp_path / "o.mkv"
        cmd = build_command(src.info, a, b, str(out), s)
        assert cmd[cmd.index("-c:a") + 1] == audio
        run(cpu_encoder(cmd, out))
        assert hashes(str(out)) == [h for _, h in src.frames[i:i + 30]], i
        assert pitch(out, 0.5) == pytest.approx(want, abs=15), i          # (15 Hz: 15 ms)
        assert pitch(piped_clip(src, a, b, tmp_path / "p.mkv", s), 0.5) == pytest.approx(want, abs=15), i


@pytest.mark.parametrize("ext,audio", [("ts", "copy"), ("ts", "aac"), ("mpg", "aac"), ("vob", "copy"), ("mp4", "copy")])
def test_an_mp4_clip_starts_at_zero_with_picture_and_sound(source, tmp_path, ext, audio):
    """The app writes MP4: its picture and sound start together at 0 and last as long as the clip."""
    src = source("mpeg2" if ext in ("mpg", "vob") else "h264", ext)
    s = ExportSettings(mode="nvenc", fps=None, audio=audio)
    for label, a in starts(src)[1:]:
        b, out = end_of(src, a, 30), tmp_path / f"{label}.mp4"
        cmd = build_command(src.info, a, b, str(out), s)
        i, j = cmd.index("-c:v"), cmd.index("-g") + 2
        x264 = ["-c:v", "libx264", "-bf", "2", "-pix_fmt", "yuv420p", "-qp"]
        run(cmd[:i] + [*x264, "18"] + cmd[j:])            # (with B-frames, as NVENC writes; -qp 0 has none)
        assert probe_streams(str(out)).has_b_frames
        times = [t for t, _ in frames(str(out))]
        assert len(times) == len(indices(src, a, b)) and abs(times[0]) < 0.001, label
        run(cmd[:i] + [*x264, "0"] + cmd[j:])
        r = run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,start_time,duration", "-of", "csv=p=0", str(out)])
        got = {x.split(",")[0]: tuple(map(float, x.split(",")[1:3])) for x in r.stdout.decode().split()}
        assert abs(got["video"][0]) < 0.001 and abs(got["audio"][0]) < 0.033, (label, got)   # (one sound packet)
        assert got["video"][1] == pytest.approx(b - a, abs=0.002) and got["audio"][1] == pytest.approx(b - a, abs=0.05), (label, got)
        assert hashes(str(out)) == [src.frames[n][1] for n in indices(src, a, b)], label


@pytest.mark.parametrize("ext", ["ts"])
def test_clips_after_a_jump_in_the_files_clock(tmp_path, ext):
    """A recording whose clock jumps 15 s ahead halfway (joined parts): the marks are on the file's clock."""
    data = b""
    for n, (offset, pic) in enumerate(((0, ""), (18, ",hflip"))):
        part = str(tmp_path / f"{n}.{ext}")
        _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=160x96:rate=30:duration=3" + pic, "-f", "lavfi", "-i", "sine=duration=3", "-c:v", "mpeg2video", "-g", "15", "-bf", "2",
                "-q:v", "3", "-pix_fmt", "yuv420p", "-c:a", "mp2", "-output_ts_offset", str(offset), part)
        data += _read(part)
    path = str(tmp_path / f"joined.{ext}")
    with open(path, "wb") as f:
        f.write(data)
    src = Source(path)
    assert src.frames[-1][0] - src.frames[0][0] > 18
    for i in (20, 47, 110, 135):
        a, b = src.frames[i][0], src.frames[i + 20][0]
        out = tmp_path / "o.mkv"
        run(cpu_encoder(build_command(src.info, a, b, str(out), NVENC), out))
        assert hashes(str(out)) == [h for _, h in src.frames[i:i + 20]], i


@pytest.mark.parametrize("audio", ["copy", "none"])
@pytest.mark.parametrize("scanned", [True, False])
@pytest.mark.parametrize("ahead", [0, 20])
@pytest.mark.parametrize("ext", ["ts", "mpg"])
def test_a_clip_over_a_join_goes_on_in_the_second_part(tmp_path, ext, ahead, scanned, audio):
    """Two recordings in one file, the second with the same times again or 20 s ahead: no picture is skipped."""
    data = b""
    for n, (offset, pic) in enumerate(((0, ""), (ahead, ",hflip"))):
        part = str(tmp_path / f"{n}.{ext}")
        _ffmpeg("-f", "lavfi", "-i", f"testsrc2=size=160x96:rate=30:duration={3 + 3 * n}" + pic, "-f", "lavfi",
                "-i", f"sine=duration={3 + 3 * n}", "-c:v", "mpeg2video", "-g", "15", "-bf", "2", "-q:v", "3",
                "-pix_fmt", "yuv420p", "-c:a", "mp2", "-output_ts_offset", str(offset), part)
        data += _read(part)
    path, out = str(tmp_path / f"joined.{ext}"), tmp_path / "o.mkv"
    with open(path, "wb") as f:
        f.write(data)
    info = probe(path)
    assert not info.steady_clock
    if not scanned:
        info.set_keyframes([], {})
    s = ExportSettings(mode="nvenc", fps=None, audio=audio)
    run(cpu_encoder(build_command(info, info.start_time, info.start_time + 5, str(out), s), out))
    assert hashes(str(out)) == hashes(path)[:150]


# ------------------------------------------------------------------ the shape of the commands
def mp4_info(**kw):
    base = dict(path="in.mp4", fps=30.0, duration=10.0, container="mov,mp4,m4a,3gp,3g2,mj2", has_b_frames=2,
                keyframes=[0.0, 2.0, 4.0], keyframe_dts={0.0: -0.07, 2.0: 1.93, 4.0: 3.93})
    return VideoInfo(**{**base, **kw})


def before_input(cmd, src):
    """The input options (-ss, -itsoffset and their values) standing directly in front of `-i src`."""
    i = cmd.index(src) - 1
    j = i
    while True:
        if cmd[j - 2] in ("-ss", "-itsoffset", "-stats_period"):
            j -= 2
        elif cmd[j - 1] in ("-copyts", "-noaccurate_seek"):
            j -= 1
        else:
            return cmd[j:i]


def after_input(cmd, src):
    """(output -ss, -t) after `-i src`."""
    i = cmd.index(src)
    assert cmd[i + 1] == "-ss" and cmd[i + 3] == "-t", cmd
    return cmd[i + 2], cmd[i + 4]


def test_a_common_mp4_and_a_closed_gop_ts_seek_as_before():
    ts = mp4_info(path="in.ts", container="mpegts", keyframe_dts={0.0: -0.07, 2.0: 1.96, 4.0: 3.96})
    for info in (mp4_info(), ts):
        for start, ss, trim in ((3.0, "2.000000", "1.000000"), (2.0, "2.000000", "0.000000"),
                                (4.5, "4.000000", "0.500000")):
            assert reencode_input(info, start) == ["-ss", ss]
            cmd = build_command(info, start, start + 1, "o.mp4", NVENC)
            src = os.path.abspath(info.path)
            assert before_input(cmd, src) == ["-ss", ss] and after_input(cmd, src) == (trim, "1.000000")
    shifted = mp4_info(fmt_start_time=1.4, start_time=1.4, keyframes=[1.4, 3.4], keyframe_dts={1.4: 1.33, 3.4: 3.33})
    assert reencode_input(shifted, 3.9) == ["-ss", "2.000000"]


def test_much_reordering_aims_the_ts_seek_earlier_and_time_zero_stays_on_the_keyframe():
    ts = mp4_info(path="in.ts", container="mpegts", has_b_frames=4, keyframe_dts={0.0: -0.4, 2.0: 1.6, 4.0: 3.6})
    args = reencode_input(ts, 3.0)
    assert args[0] == "-itsoffset" and args[2] == "-ss"
    ss, shift = float(args[3]), float(args[1])
    assert ss < 2.0 - (0.4 - export.DTS_SEEK_HEURISTIC) and shift == pytest.approx(-(2.0 - ss))
    assert reencode_input(ts, 2.0) == args                        # on the keyframe: the same aim
    cmd = build_command(ts, 3.0, 4.0, "o.mp4", NVENC)
    assert after_input(cmd, os.path.abspath("in.ts")) == ("1.000000", "1.000000")   # output side as before
    ts.has_b_frames = 0                                           # ffmpeg aims at -ss itself then
    assert float(reencode_input(ts, 3.0)[3]) == pytest.approx(2.0 - 0.4 - ts.frame_duration)


def test_a_jump_in_the_sound_alone_is_found(tmp_path):
    """The picture runs on and the sound's times jump 12 s ahead: the clip's sound must not stop there."""
    path, out = str(tmp_path / "in.vob"), tmp_path / "o.mkv"
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=160x96:rate=30:duration=6", "-f", "lavfi", "-i", "sine=duration=6:sample_rate=48000",
            "-c:v", "mpeg2video", "-g", "15", "-bf", "2", "-q:v", "3", "-pix_fmt", "yuv420p", "-c:a", "ac3", "-f", "vob", path)
    assert probe(path).steady_clock
    data, i, n = bytearray(_read(path)), 0, 0
    while (i := data.find(b"\x00\x00\x01\xbd", i)) >= 0:                   # the PES packets of the AC-3 sound
        if data[i + 7] & 0x80:
            p = data[i + 9:i + 14]
            pts = (p[0] >> 1 & 7) << 30 | p[1] << 22 | p[2] >> 1 << 15 | p[3] << 7 | p[4] >> 1
            if pts > 2.5 * 90000:
                pts, n = pts + 12 * 90000, n + 1
                data[i + 9:i + 14] = bytes([p[0] & 0xF1 | pts >> 30 << 1, pts >> 22 & 255, pts >> 14 & 254 | 1,
                                            pts >> 7 & 255, pts << 1 & 254 | 1])
        i += 4
    assert n > 5
    with open(path, "wb") as f:
        f.write(data)
    info = probe(path)
    assert info.keyframes and not info.steady_clock
    run(cpu_encoder(build_command(info, info.start_time + 1, info.start_time + 4, str(out), NVENC), out))
    r = run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "packet=pts_time", "-of", "csv=p=0", str(out)])
    assert float(r.stdout.decode().split()[-1].strip(",")) > 2.7


def test_the_clock_check_knows_a_steady_file(monkeypatch):
    def steady(*packets):
        monkeypatch.setattr(probemod, "_run", lambda *a, **k: "\n".join(f"{p},___" for p in packets))
        return scan_keyframes("x", clock=True)[1].steady_clock

    assert steady("video,0,1.1,1.0", "audio,1,0.9,0.9", "video,0,1.2,1.04", "audio,1,1.3,1.3", "video,0,N/A,N/A")
    assert steady("video,0,1,1", "audio,1,1,1", "audio,2,50,50", "video,0,2,2")        # a track no export reads
    assert not steady("video,0,1,1", "video,0,0.8,0.8")                                # back
    assert not steady("video,0,1,1", "video,0,12,12")                                  # ahead
    assert not steady("video,0,1,1", "audio,1,1,1", "video,0,1.1,1.1", "audio,1,0.8,0.8")
    assert not steady("video,0,1,1", "audio,1,6,6", "video,0,11.04,11.04")             # ahead, with a packet between
    assert not steady("video,0,1,1", "audio,1,13,13", "video,0,1.1,1.1", "audio,1,13.1,13.1")   # far apart


@pytest.mark.parametrize("track", ["video", "audio"])
def test_a_jump_hidden_by_a_packet_of_the_other_track_is_found(tmp_path, track):
    """Just over 10 s ahead in one track, with the other's packets in between: ffmpeg still corrects it."""
    path, out = str(tmp_path / "in.vob"), tmp_path / "o.mkv"
    if track == "video":
        jump = ["-packetsize", "512", "-bsf:v", "setts=pts=PTS+251*gte(N\\,25):dts=DTS+251*gte(N\\,25)"]
    else:
        jump = ["-packetsize", "2048", "-af", "asetpts=PTS+481920*gte(T\\,0.48)"]
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=32x32:rate=25:duration=2.2", "-f", "lavfi", "-i", "sine=r=48000:d=1.3",
            "-c:v", "mpeg2video", "-g", "1", "-bf", "0", "-q:v", "3", "-pix_fmt", "yuv420p", "-c:a", "mp2", "-b:a", "32k",
            *jump, "-fps_mode", "passthrough", "-f", "vob", path)
    info = probe(path)
    assert info.keyframes and not info.steady_clock
    run(cpu_encoder(build_command(info, info.start_time, info.start_time + 2, str(out), NVENC), out))
    assert len(frames(str(out))) >= 49
    r = run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "packet=pts_time", "-of", "csv=p=0", str(out)])
    assert float(r.stdout.decode().split()[-1].strip(",")) > 1.2          # (the sound is 1.3 s long)


def test_the_app_window_exports_an_mpg_on_its_own_clock(source):
    """What the scan found reaches the export through the window's worker thread."""
    from simplecut.app import MainWindow
    src, w = source("mpeg2", "mpg"), MainWindow()
    try:
        w.open_file(src.path)
        end = time.time() + 30
        while not (w.info and w.info.keyframes) and time.time() < end:
            APP.processEvents()
            time.sleep(0.01)
        assert w.info.steady_clock
        cmd = build_command(w.info, w.info.start_time + 1, w.info.start_time + 2, "o.mp4", NVENC)
        assert "-copyts" in before_input(cmd, os.path.abspath(src.path))
    finally:
        w.close()
        w.deleteLater()


def test_the_scan_with_the_clock_check_finds_the_same_keyframes(source):
    path = source("mpeg2", "mpg").path
    plain, checked = scan_keyframes(path), scan_keyframes(path, clock=True)
    assert checked == plain and checked[1].open_cuts == plain[1].open_cuts
    assert checked[1].steady_clock and not plain[1].steady_clock


def test_an_mpg_keeps_its_own_clock_unless_it_jumps():
    ps = mp4_info(path="in.mpg", container="mpeg", fmt_start_time=0.5, start_time=0.52, keyframes=[0.52, 2.52],
                  keyframe_dts={0.52: 0.45, 2.52: 2.45}, steady_clock=True)
    own = ["-copyts", "-stats_period", "0.1", "-noaccurate_seek", "-itsoffset"]
    assert reencode_input(ps, 3.0) == [*own, "-2.520000", "-ss", "2.020000"]
    assert reencode_input(ps, 0.6) == [*own, "-0.520000", "-ss", "0.020000"]
    ps.keyframe_dts = {0.52: 0.12, 2.52: 2.12}                    # much reordering: aim before the dts
    ss = 2.02 - (0.4 - export.DTS_SEEK_HEURISTIC + ps.frame_duration)
    assert reencode_input(ps, 3.0) == [*own, "-2.520000", "-ss", f"{ss:.6f}"]
    assert reencode_input(ps, 0.6) == [*own, "-0.520000"]
    ps.steady_clock = False
    assert reencode_input(ps, 3.0) == ["-ss", "2.020000"]
    ps.steady_clock, ps.keyframes, ps.keyframe_dts = True, [], {}  # not scanned yet: not known
    assert reencode_input(ps, 3.0) == ["-ss", "0.020000"]


def first_gop_info(container, **kw):
    return mp4_info(**{**dict(container=container, fmt_start_time=0.5, start_time=0.52, keyframes=[0.52, 2.52],
                              keyframe_dts={0.52: 0.1, 2.52: 2.1}), **kw})


@pytest.mark.parametrize("container", ["flv", "avi"])
def test_a_clip_in_the_first_gop_of_flv_or_avi_has_no_input_seek(container):
    info = first_gop_info(container)
    for start in (0.52, 0.6, 2.0):
        assert reencode_input(info, start) == ["-itsoffset", "-0.020000"]
    assert reencode_input(mp4_info(container=container), 1.0) == []
    assert reencode_input(mp4_info(container=container, keyframes=[]), 1.0) == []    # (not scanned yet)
    late_key = mp4_info(container=container, keyframes=[0.0333, 2.0])                 # (an AVI's first keyframe)
    assert reencode_input(late_key, 0.0333) == ["-itsoffset", "-0.033300"]
    assert reencode_input(info, 2.6) == ["-ss", "2.020000"]


@pytest.mark.parametrize("container", ["mov,mp4,m4a,3gp,3g2,mj2", "matroska,webm"])
def test_a_clip_in_the_first_gop_of_other_files_seeks_as_before(container):
    info = first_gop_info(container)
    for start in (0.52, 0.6, 2.0):
        assert reencode_input(info, start) == ["-ss", "0.020000"]


def test_a_ts_clock_counts_from_the_tracks_the_command_reads():
    # (a lossless cut: the sound starts at 1.4, the picture a second later, its keyframe's dts 0.5 s before)
    info = mp4_info(container="mpegts", fmt_start_time=1.4, start_time=2.4, has_audio=True, audio_start_time=1.4,
                    keyframes=[2.4, 4.4], keyframe_dts={2.4: 1.9, 4.4: 3.9})
    ss = 1.0 - (0.5 - export.DTS_SEEK_HEURISTIC + info.frame_duration)
    assert reencode_input(info, 2.4) == ["-ss", f"{ss:.6f}"]                        # (counts from the picture)
    both = reencode_input(info, 2.4, audio=True)
    assert both == ["-itsoffset", f"{ss - 1.0:.6f}", "-ss", f"{ss:.6f}"]
    assert reencode_input(info, 2.4, video=False, audio=True) == both
    info.audio_start_time = None
    assert reencode_input(info, 2.4, audio=True) == both                             # (not known: the file's start)
    late = mp4_info(container="mpegts", has_audio=True, audio_start_time=0.3)        # sound that starts later
    assert reencode_input(late, 0.5, audio=True) == []
    assert reencode_input(late, 0.5, video=False, audio=True) == ["-itsoffset", "0.300000"]


@pytest.mark.parametrize("kind", ["hevc-many", "h264"])
def test_a_clip_of_a_lossless_ts_cut_holds_every_frame(source, tmp_path, kind):
    """In the app's own lossless .ts cuts the sound starts up to a second before the picture."""
    whole = source(kind, "ts")
    cut = str(tmp_path / "cut.ts")
    ks = whole.info.keyframes
    run(build_command(whole.info, ks[2], ks[-1], cut, ExportSettings(mode="lossless")))
    src = Source(cut)
    assert src.info.start_time - src.info.fmt_start_time > 0.2
    for i in (0, 1, 7):
        a, b = src.frames[i][0], src.frames[i + 12][0]
        want = [h for _, h in src.frames[i:i + 12]]
        for info in (src.info, probe_streams(cut)):      # (the second: exported before the keyframes are found)
            for sound in ("copy", "none"):
                out = tmp_path / "o.mkv"
                s = ExportSettings(mode="nvenc", fps=None, audio=sound)
                run(cpu_encoder(build_command(info, a, b, str(out), s), out))
                assert hashes(str(out)) == want, (i, sound, len(info.keyframes))
        v0, vlen, a0, alen = clip_streams(piped_clip(src, a, b, tmp_path / "p.mkv"))
        assert abs(v0 - a0) < 0.026 and abs(alen - (b - a)) < 0.05, (i, v0, a0, alen)
        assert len(hashes(str(tmp_path / "p.mkv"))) == 12


@pytest.mark.parametrize("info,start", [
    (mp4_info(), 3.0), (mp4_info(), 2.0), (mp4_info(), 1.0),
    (mp4_info(path="in.ts", container="mpegts", has_b_frames=4, keyframe_dts={0.0: -0.4, 2.0: 1.6, 4.0: 3.6}), 3.0),
    (mp4_info(path="in.ts", container="mpegts", has_b_frames=4, keyframe_dts={0.0: -0.4, 2.0: 1.6, 4.0: 3.6}), 1.0),
    (mp4_info(path="in.flv", container="flv"), 1.0),
])
def test_all_four_places_seek_the_same(info, start, tmp_path):
    info.has_audio, info.audio_codec = True, "aac"
    src = os.path.abspath(info.path)
    end = start + 1.0
    out = str(tmp_path / "o.mp4")
    plain = build_command(info, start, end, out, NVENC)
    png = build_frames_command(info, start, end, str(tmp_path), "c", NVENC)
    pairs = build_piped_commands(info, start, end, out, NVENC, 0, False, SIZE, SIZE)
    (dec_hw, enc), (dec, _) = pairs
    cmds = [plain, png, dec, dec_hw, enc]
    assert len({tuple(before_input(c, src)) for c in cmds}) == 1
    assert before_input(plain, src) == reencode_input(info, start)
    assert len({after_input(c, src) for c in cmds}) == 1 and after_input(plain, src)[1] == "1.000000"
    trim = after_input(plain, src)[0]
    # the encoder's picture starts where the audio trim does
    assert float(enc[enc.index("-itsoffset") + 1]) == pytest.approx(float(trim) + 0.0005)
    assert enc.index("pipe:0") < enc.index(src)


def test_progress_skips_a_report_without_a_time():
    """With -copyts ffmpeg can write its "no time yet" value, which would show as 100%."""
    report = b"out_time_us=1000000\r\nout_time_us=9223372036853300000\r\nout_time_us=2000000\r\nprogress=end\r\n"

    for cut in range(len(report)):            # (the pipe can hand over any part of it)
        parts, seen = [report[:cut], report[cut:]], []
        job = export.ExportJob(["ffmpeg"], 10.0)
        job.progress.connect(seen.append)
        job.proc = type("Proc", (), {"readAllStandardOutput": lambda self: parts.pop(0)})()
        job._on_stdout()
        job._on_stdout()
        assert seen == pytest.approx([0.1, 0.2, 1.0]), cut
