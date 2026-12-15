"""Lossless cuts that lost their last frames: H.264, HEVC and Xvid in AVI (no display times in the file),
and .mpg files whose sound ffmpeg misreads as a jump in time after a seek.

Run with:  python -m pytest tests   (from the app folder, inside its .venv).
"""
import os
import subprocess

import av
import pytest

from test_core import APP  # noqa: F401 (sets up Qt, the settings file and sys.path)
from test_open_gop_cuts import LOSSLESS, X265, _ffmpeg, hashes, run_cut

from simplecut import export, probe as probemod  # noqa: E402
from simplecut.export import build_command  # noqa: E402
from simplecut.probe import KeyframeScanCancelled, VideoInfo, have_ffmpeg, probe, scan_keyframes  # noqa: E402

pytestmark = pytest.mark.skipif(not have_ffmpeg(), reason="ffmpeg/ffprobe not on PATH")

KINDS = {   # name: (encoder, its arguments, frames shown before a keyframe but stored after it)
    "h264": ("libx264", ["-g", "24", "-bf", "3", "-x264-params", "open-gop=1:b-adapt=0:scenecut=0"], True),
    "h264-closed": ("libx264", ["-g", "24", "-bf", "3", "-x264-params", "scenecut=0"], False),
    "hevc": ("libx265", ["-x265-params", X265 + "keyint=24:min-keyint=24:bframes=4"], True),
    "hevc-closed": ("libx265", ["-x265-params", X265 + "keyint=24:min-keyint=24:bframes=4:open-gop=0"], False),
    "xvid": ("libxvid", ["-g", "24", "-bf", "2", "-q:v", "3"], True),
    "xvid-1": ("libxvid", ["-g", "24", "-bf", "1", "-q:v", "3"], True),
}


@pytest.fixture(scope="module")
def avi(tmp_path_factory):
    """(path, probe, hash of every frame, number of each keyframe's frame) of an AVI."""
    folder, made = tmp_path_factory.mktemp("avi"), {}

    def get(kind, rate="30"):
        if (kind, rate) not in made:
            encoder, args, _ = KINDS[kind]
            name = f"{kind}_{rate.replace('/', '-')}"
            first = str(folder / f"{name}.{'avi' if 'xvid' in kind else 'nut'}")
            path = str(folder / f"{name}.avi")
            _ffmpeg("-f", "lavfi", "-i", f"testsrc2=size=160x96:rate={rate}:duration=4.3", "-f", "lavfi", "-i",
                    "sine=duration=4.3", "-c:v", encoder, *args, "-pix_fmt", "yuv420p", "-c:a", "mp2", first)
            if first != path:
                _ffmpeg("-i", first, "-c", "copy", path)
            with av.open(path) as c:
                keys = [n for n, f in enumerate(c.decode(video=0)) if f.key_frame]
            made[kind, rate] = path, probe(path), hashes(path), keys
        return made[kind, rate]
    return get


@pytest.mark.parametrize("rate", ["25", "30", "30000/1001"])
@pytest.mark.parametrize("kind", list(KINDS))
def test_an_avi_cut_holds_every_frame(avi, tmp_path, kind, rate):
    path, info, frames, keys = avi(kind, rate)
    assert len(info.keyframes) == len(keys) >= 4      # (an Xvid placeholder is no keyframe)
    marks = list(zip(info.keyframes, keys))
    # (the encoder may well show nothing before one of the keyframes)
    assert len(info.open_cuts) >= 2 if KINDS[kind][2] else not info.open_cuts
    for i, (a, first) in enumerate(marks[:-1]):
        for b, end in marks[i + 1:]:
            out = str(tmp_path / "cut.avi")
            job = run_cut(info, a, b, out)
            extra = 1 if b in info.open_cuts else 0   # the Out keyframe, which the last frames need
            assert hashes(out) == frames[first:end + extra], (first, end)
            assert job.warning == (export.EXTRA_FRAME if extra else "")
            assert export.has_extra_frame(info, b) == bool(extra)


@pytest.mark.parametrize("size", ["32x32", "64x64"])
def test_a_still_frame_of_a_few_bytes_is_no_placeholder(tmp_path, size):
    path = str(tmp_path / "still.avi")
    _ffmpeg("-f", "lavfi", "-i", f"color=black:size={size}:rate=25:duration=2", "-c:v", "mpeg4", "-bf", "2",
            "-g", "12", "-q:v", "3", path)
    info = probe(path)
    k = info.keyframes[1]
    out = str(tmp_path / "cut.avi")
    run_cut(info, info.start_time, k, out)
    assert k in info.open_cuts and len(hashes(out)) == 13        # the GOP of 12 and the Out keyframe


def test_out_on_an_xvid_keyframe_at_the_very_end(tmp_path):
    path, out = str(tmp_path / "end.avi"), str(tmp_path / "cut.avi")
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=160x96:rate=25:duration=3", "-c:v", "libxvid", "-bf", "2",
            "-g", "12", "-q:v", "3", path)
    info, frames = probe(path), hashes(path)
    with av.open(path) as c:
        assert [n for n, f in enumerate(c.decode(video=0)) if f.key_frame][-1] == len(frames) - 1
    run_cut(info, info.start_time, info.keyframes[-1], out)
    assert hashes(out) == frames


def test_an_avi_without_the_filter_is_cut_as_before(avi, monkeypatch):
    path, info, _, _ = avi("h264")
    assert len(info.open_cuts) == len(info.keyframes) - 1
    run = probemod._run

    def no_filter(args, on_start=None):
        if args[0] == "ffmpeg":
            raise RuntimeError("Unknown bitstream filter 'dts2pts'")
        return run(args, on_start)
    monkeypatch.setattr(probemod, "_run", no_filter)
    old = probe(path)
    assert old.keyframes == info.keyframes and old.open_cuts == {}
    k = old.keyframes[2]
    cmd = build_command(old, old.start_time, k, "o.avi", LOSSLESS)
    assert float(cmd[cmd.index("-t") + 1]) == pytest.approx(old.keyframe_dts[k] - 0.5 / old.fps, abs=1e-5)


def test_the_second_pass_is_for_avi_only_and_can_be_cancelled(monkeypatch):
    calls = []

    def run(args, on_start=None):
        calls.append(args[0])
        return "0.04,0.0,K__\n" if args[0] == "ffprobe" else ""
    monkeypatch.setattr(probemod, "_run", run)
    for container, codec, b, want in (("avi", "h264", 2, "h264"), ("avi", "h264", 0, ""),
                                      ("mov,mp4,m4a,3gp,3g2,mj2", "h264", 2, ""), ("avi", "mpeg4", 1, "mpeg4")):
        info = VideoInfo(path="x", container=container, codec=codec, has_b_frames=b)
        assert probemod.avi_reordered(info) == want
    scan_keyframes("x")
    assert calls == ["ffprobe"]
    scan_keyframes("x", avi="h264")
    assert calls == ["ffprobe", "ffprobe", "ffmpeg"]
    del calls[:]
    with pytest.raises(KeyframeScanCancelled):
        scan_keyframes("x", None, lambda: bool(calls), avi="hevc")
    assert calls == ["ffprobe"]


def test_the_filters_list_is_read_right(monkeypatch):
    unknown = -(2 ** 63)
    packets = [(0, 2), (1, 5), (2, 4),             # a keyframe nothing is shown before
               (3, 9), (4, 7), (5, 8), (6, 12),    # two leading packets
               (7, 15), (8, 14), (9, unknown), (10, 11),   # one; the filter has no time for the next
               (11, 20), (12, 18)]                 # one, and the file ends
    out = "#software: x\n#tb 0: 1/10\n#media_type 0: video\n" + "".join(
        f"0, {d:10d}, {p:10d},        1,     1234, 0x12345678\n" for d, p in packets)
    monkeypatch.setattr(probemod, "_run", lambda args, on_start=None: out)
    dts = [f"{d / 10:.6f}" for d, _ in packets]
    keys = [(0, 0.1), (3, 0.4), (7, 0.8), (11, 1.2)]
    cuts = probemod._open_cuts_from_video("x", keys, dts)
    assert cuts == {0.4: pytest.approx(0.55), 0.8: pytest.approx(0.85), 1.2: pytest.approx(1.25)}
    dts[5] = "0.480000"        # the filter gave it another dts, so its pts is a guess too
    assert probemod._open_cuts_from_video("x", keys, dts)[0.4] == pytest.approx(0.44)
    assert probemod._open_cuts_from_video("x", keys, dts[1:]) == {}


# ------------------------------------------------------------------ .mpg
@pytest.fixture(scope="module", params=["open", "closed"])
def mpg(request, tmp_path_factory):
    path = str(tmp_path_factory.mktemp("mpg") / f"{request.param}.mpg")
    closed = ["-flags", "+cgop", "-sc_threshold", "1000000000"] if request.param == "closed" else []
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=160x96:rate=30000/1001:duration=4", "-f", "lavfi", "-i",
            "sine=duration=4", "-c:v", "mpeg2video", "-g", "15", "-bf", "2", "-q:v", "3", *closed,
            "-pix_fmt", "yuv420p", "-c:a", "mp2", path)
    with av.open(path) as c:
        keys = [n for n, f in enumerate(c.decode(video=0)) if f.key_frame]
    return path, probe(path), hashes(path), keys


def _with_the_old_clock(cmd):
    i = cmd.index("-copyts")
    return cmd[:i] + cmd[cmd.index("-ss"):]


def test_ffmpeg_still_loses_frames_without_the_own_clock(mpg, tmp_path):
    """(Otherwise the test below proves nothing.)"""
    path, info, frames, keys = mpg
    short = 0
    for n in range(1, len(keys) - 1):
        cmd = build_command(info, info.keyframes[n], info.keyframes[n + 1], str(tmp_path / "cut.ts"), LOSSLESS)
        subprocess.run(_with_the_old_clock(cmd), capture_output=True, check=True)
        short += len(hashes(str(tmp_path / "cut.ts"))) < keys[n + 1] - keys[n]
    assert short


@pytest.mark.parametrize("ext", ["mpg", "ts", "mp4", "mov"])
def test_an_mpg_cut_holds_every_frame(mpg, tmp_path, ext):
    path, info, frames, keys = mpg
    assert info.steady_clock and len(info.keyframes) == len(keys) >= 8
    marks = list(zip(info.keyframes, keys))
    for i, (a, first) in enumerate(marks[:-1]):
        for b, end in marks[i + 1:]:
            out = str(tmp_path / f"cut.{ext}")
            run_cut(info, a, b, out)
            extra = 1 if b in info.open_cuts and ext in ("mpg", "ts") else 0
            assert hashes(out) == frames[first:end + extra], (first, end)


def _packets(path, kind):
    with av.open(path) as c:
        stream = getattr(c.streams, kind)[0]
        return {bytes(p): float(p.pts * p.time_base) for p in c.demux(stream) if p.size and p.pts is not None}


def test_the_sound_of_an_mpg_cut_stays_with_the_picture(tmp_path):
    path, out = str(tmp_path / "src.mpg"), str(tmp_path / "cut.ts")
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=160x96:rate=30000/1001:duration=6", "-f", "lavfi", "-i",
            "aevalsrc=sin(2*PI*(200+100*t)*t):s=44100:d=6", "-c:v", "mpeg2video", "-g", "15", "-bf", "2", "-q:v", "3",
            "-pix_fmt", "yuv420p", "-c:a", "mp2", path)       # (a rising tone: no two packets are the same)
    info, video, sound = probe(path), _packets(path, "video"), _packets(path, "audio")
    for a, b in zip(info.keyframes[1:], info.keyframes[3:]):
        run_cut(info, a, b, out)
        shifts = {round(t - video[p], 3) for p, t in _packets(out, "video").items() if p in video}
        assert max(shifts) - min(shifts) < 0.002
        ours = [t - sound[p] for p, t in _packets(out, "audio").items() if p in sound]
        assert len(ours) > 10 and all(abs(x - min(shifts)) < 0.1 for x in ours), (a, b)


def test_only_a_steady_mpg_keeps_its_own_clock():
    info = VideoInfo(path="in.mpg", fps=25.0, duration=10.0, container="mpeg", codec="mpeg2video", has_b_frames=1,
                     start_time=0.5, fmt_start_time=0.4, keyframes=[0.5, 2.5, 4.5],
                     keyframe_dts={0.5: 0.46, 2.5: 2.46, 4.5: 4.46}, steady_clock=True)
    cmd = build_command(info, 2.5, 4.5, "o.mpg", LOSSLESS)
    i = cmd.index("-i")
    assert cmd[i - 8:i] == ["-copyts", "-stats_period", "0.1", "-noaccurate_seek", "-itsoffset", "-2.500000",
                            "-ss", "2.100000"]
    assert cmd[i + 2:i + 4] == ["-t", "1.959000"]
    assert "-copyts" not in build_command(info, 0.5, 4.5, "o.mpg", LOSSLESS)     # no seek, no wrong times
    info.steady_clock = False
    cmd = build_command(info, 2.5, 4.5, "o.mpg", LOSSLESS)
    assert "-copyts" not in cmd and "-itsoffset" not in cmd
