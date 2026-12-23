"""Lossless cuts of open-GOP video (frames stored after a keyframe but shown before it), hiding the
Out keyframe in MP4/MOV (mp4edit), and MPEG-TS cuts that started a GOP late.

Run with:  python -m pytest tests   (from the app folder, inside its .venv).
"""
import hashlib
import os
import random
import shutil
import struct
import subprocess
import sys
import time

import av
import pytest

from test_core import APP, _run_job  # (sets up Qt, the settings file and sys.path)

from simplecut import export, probe as probemod  # noqa: E402
from simplecut.export import ExportJob, ExportSettings, build_command, make_export_job  # noqa: E402
from simplecut.probe import VideoInfo, have_ffmpeg, probe  # noqa: E402

pytestmark = pytest.mark.skipif(not have_ffmpeg(), reason="ffmpeg/ffprobe not on PATH")

LOSSLESS = ExportSettings(mode="lossless")
X265 = "log-level=error:scenecut=0:"
KINDS = {   # name: (encoder, its arguments, seconds)
    "hevc": ("libx265", ["-x265-params", X265 + "keyint=30:min-keyint=30:bframes=4"], 4),
    "hevc-many": ("libx265", ["-x265-params", X265 + "keyint=16:min-keyint=16:bframes=8:b-adapt=0"], 3),
    "h264": ("libx264", ["-g", "24", "-bf", "3", "-x264-params", "open-gop=1:b-adapt=0:scenecut=0"], 4),
    "mpeg2": ("mpeg2video", ["-g", "15", "-bf", "2", "-q:v", "3"], 3),
    "mpeg4": ("mpeg4", ["-g", "15", "-bf", "2", "-q:v", "3"], 3),
    "closed": ("libx264", ["-g", "24", "-bf", "3", "-x264-params", "scenecut=0"], 4),
}


def _ffmpeg(*args):
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", *args], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    assert r.returncode == 0, r.stderr[-500:]


def _read(path):
    with open(path, "rb") as f:
        return f.read()


def _write(path, data):
    with open(path, "wb") as f:
        f.write(data)


def frames(path):
    """(time, hash of the decoded picture) of every frame shown."""
    with av.open(path) as c:
        return [(f.time, hashlib.md5(f.to_ndarray().tobytes()).hexdigest()) for f in c.decode(video=0)]


def hashes(path):
    return [h for _, h in frames(path)]


class Source:
    def __init__(self, path):
        self.path, self.info, self.frames = path, probe(path), frames(path)
        assert len({h for _, h in self.frames}) == len(self.frames)   # every picture is told apart

    def wanted(self, a, b):
        return [h for t, h in self.frames if a - 0.001 <= t < b - 0.001]


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    folder, made = tmp_path_factory.mktemp("gops"), {}
    encoders = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout

    def get(kind, ext="mp4") -> Source:
        if (kind, ext) not in made:
            encoder, args, seconds = KINDS[kind]
            if f" {encoder} " not in encoders:
                pytest.skip(f"no {encoder} in this ffmpeg")
            path = str(folder / f"{kind}.{ext}")
            _ffmpeg("-f", "lavfi", "-i", f"testsrc2=size=160x96:rate=30:duration={seconds}",
                    "-f", "lavfi", "-i", f"sine=duration={seconds}", "-c:v", encoder, *args,
                    "-pix_fmt", "yuv420p", "-c:a", "aac", path)
            made[kind, ext] = Source(path)
        return made[kind, ext]
    return get


def run_cut(info, a, b, out):
    job = make_export_job(info, a, b, str(out), LOSSLESS)
    got = _run_job(job, timeout=60)
    assert got and got[0][0] is True, got
    return job


def leading(info, k):
    """How many packets are stored after the keyframe at pts k and shown before it."""
    out = subprocess.run(["ffprobe", "-v", "error", "-fflags", "+genpts", "-select_streams", "v:0", "-show_entries",
                          "packet=pts_time", "-of", "csv=p=0", info.path], capture_output=True, text=True).stdout
    pts = [float(x.strip(",")) for x in out.split() if x.strip(",") != "N/A"]
    return sum(1 for p in pts[pts.index(k) + 1:] if p < k)


# ------------------------------------------------------------------ the cuts
@pytest.mark.parametrize("ext", ["mp4", "mov", "mkv", "ts"])
@pytest.mark.parametrize("kind", ["hevc", "hevc-many", "h264", "mpeg2"])
def test_every_out_keyframe_keeps_the_frames_before_it(source, tmp_path, kind, ext):
    src = source(kind, ext)
    info = src.info
    outs = [k for k in info.keyframes[1:] if k < info.end_time - 1.5 * info.frame_duration]
    counts = [leading(info, k) for k in outs]
    assert len(outs) >= 3 and max(counts) >= (3 if kind == "hevc-many" else 1), counts
    for start in (info.start_time, info.keyframes[1]):
        for out_kf, lead in zip(outs, counts):
            if out_kf <= start:
                continue
            out = str(tmp_path / f"cut.{ext}")
            job = run_cut(info, start, out_kf, out)
            got, want = hashes(out), src.wanted(start, out_kf)
            if ext in ("mp4", "mov") or not lead:
                assert got == want, (start, out_kf, lead, len(got), len(want))
                assert job.warning == ""
            else:
                assert got == want + src.wanted(out_kf, out_kf + 0.01), (start, out_kf, lead, len(got), len(want))
                assert "one extra frame" in job.warning


def test_a_closed_gop_cut_runs_the_same_command_as_before(source):
    """(The expected times are the ones 1.12.0 used; since 1.13.2 an MKV's clock starts at In, and MP4 and TS cuts
    end 5 us earlier, so that rounded times can't let the Out keyframe through.)"""
    for ext, clock, ss, t in (("mp4", [], "0.800000", "1.533328"),
                              ("mkv", ["-itsoffset", "0.131435"], "0.931435", "1.533000"),
                              ("ts", [], "0.823223", "1.533328")):
        info = source("closed", ext).info
        out = os.path.abspath(f"cut.{ext}")
        assert build_command(info, info.keyframes[1], info.keyframes[3], out, LOSSLESS) == [
            "ffmpeg", "-y", "-hide_banner", "-nostats", "-progress", "pipe:1", *clock, "-ss", ss, "-i", info.path,
            "-t", t, "-map", "0", "-c", "copy", "-avoid_negative_ts", "make_zero",
            *(["-movflags", "+faststart"] if ext == "mp4" else []), out]


def test_the_output_type_decides_not_the_source(source, tmp_path):
    mkv, mp4 = source("hevc-many", "mkv"), source("hevc-many", "mp4")
    a, b = mkv.info.keyframes[1], mkv.info.keyframes[3]
    job = run_cut(mkv.info, a, b, tmp_path / "from_mkv.mp4")
    assert hashes(str(tmp_path / "from_mkv.mp4")) == mkv.wanted(a, b) and job.warning == ""
    a, b = mp4.info.keyframes[1], mp4.info.keyframes[3]
    job = run_cut(mp4.info, a, b, tmp_path / "from_mp4.mkv")
    assert hashes(str(tmp_path / "from_mp4.mkv")) == mp4.wanted(a, b + 0.01)
    assert job.warning == export.EXTRA_FRAME


@pytest.mark.parametrize("ext", ["m4v", "3gp"])
def test_m4v_and_3gp_hide_the_frame_too(source, tmp_path, ext):
    src = source("h264")
    a, b = src.info.keyframes[1], src.info.keyframes[3]
    job = run_cut(src.info, a, b, tmp_path / f"cut.{ext}")
    assert hashes(str(tmp_path / f"cut.{ext}")) == src.wanted(a, b) and job.warning == ""


def test_out_on_a_last_keyframe_that_only_its_leading_frames_follow(source, tmp_path):
    src = source("mpeg2")
    info = src.info
    last = info.keyframes[-1]
    assert last == pytest.approx(src.frames[-1][0], abs=1e-5) and leading(info, last) >= 1   # the last frame
    job = run_cut(info, info.keyframes[1], last, tmp_path / "cut.mp4")
    assert hashes(str(tmp_path / "cut.mp4")) == src.wanted(info.keyframes[1], last) and job.warning == ""
    job = run_cut(info, info.keyframes[1], last, tmp_path / "cut.ts")
    assert hashes(str(tmp_path / "cut.ts")) == src.wanted(info.keyframes[1], 99)
    assert job.warning == export.EXTRA_FRAME and info.open_cuts[last] == last


@pytest.mark.parametrize("ext", ["mp4", "ts"])
def test_a_cut_to_the_end_of_the_video_has_nothing_extra(source, tmp_path, ext):
    src = source("hevc-many", ext)
    job = run_cut(src.info, src.info.keyframes[2], src.info.end_time, tmp_path / f"cut.{ext}")
    assert hashes(str(tmp_path / f"cut.{ext}")) == src.wanted(src.info.keyframes[2], 99)
    assert job.warning == "" and not export.has_extra_frame(src.info, src.info.end_time)


def test_avi_keeps_them_for_the_codecs_whose_frame_times_can_be_rebuilt(source, tmp_path):
    for kind in ("mpeg4", "mpeg2"):
        src = source(kind, "avi")
        a, b = src.info.keyframes[1], src.info.keyframes[3]
        assert leading(src.info, b) == 2
        job = run_cut(src.info, a, b, tmp_path / "cut.avi")
        assert hashes(str(tmp_path / "cut.avi")) == src.wanted(a, b + 0.01)
        assert job.warning == export.EXTRA_FRAME
    # a codec the scan finds no open GOPs for: half a frame in front of the keyframe's own dts
    info = VideoInfo(path="in.avi", fps=25.0, duration=10.0, container="avi", codec="vc1", has_b_frames=2,
                     keyframes=[0.0, 2.0, 4.0], keyframe_dts={0.0: 0.0, 2.0: 1.96, 4.0: 3.96}, open_cuts={4.0: 3.99})
    cmd = build_command(info, 0.0, 4.0, "o.avi", LOSSLESS)
    assert cmd[cmd.index("-t") + 1] == "3.940000" and not export.has_extra_frame(info, 4.0)


# ------------------------------------------------------------------ MPEG-TS starts
@pytest.mark.parametrize("kind", ["hevc", "hevc-many"])
def test_a_ts_cut_starts_on_the_in_keyframe(source, tmp_path, kind):
    src = source(kind, "ts")
    for k in src.info.keyframes[1:-1]:
        run_cut(src.info, k, src.info.end_time, tmp_path / "cut.ts")
        assert hashes(str(tmp_path / "cut.ts")) == src.wanted(k, 99), k
    # (pts - dts above 3/23 s is what ffmpeg's own early aim can't cover)
    assert kind == "hevc" or any(export.ts_seek_shift(src.info, k) > 0 for k in src.info.keyframes)


def test_the_ts_aim_moves_only_when_ffmpegs_own_is_late(source):
    for kind in ("closed", "mpeg2"):
        info = source(kind, "ts").info
        near = [k for k in info.keyframes[1:] if k - info.keyframe_dts[k] < 3 / 23]
        assert len(near) >= 2
        for k in near:
            cmd = build_command(info, k, info.end_time + 1, "o.ts", LOSSLESS)
            assert float(cmd[cmd.index("-ss") + 1]) == pytest.approx(k - info.fmt_start_time, abs=1e-6)
    info = VideoInfo(path="in.ts", fps=30.0, duration=10.0, start_time=1.4, fmt_start_time=1.4, container="mpegts",
                     has_b_frames=2, keyframes=[1.4, 3.4], keyframe_dts={1.4: 1.2, 3.4: 3.2})
    cmd = build_command(info, 3.4, 11.4, "o.ts", LOSSLESS)
    ss, t = float(cmd[cmd.index("-ss") + 1]), float(cmd[cmd.index("-t") + 1])
    assert ss + 1.4 - 3 / 23 == pytest.approx(3.2 + 0.001, abs=2e-6)     # just past the keyframe's dts
    assert ss + t == pytest.approx(2.0 + 8.0, abs=2e-6)                  # and the same end
    info.has_b_frames = 0                                                # ffmpeg aims at -ss itself then
    assert export.ts_seek_shift(info, 3.4) == pytest.approx(0.199)
    info.container = "mov,mp4,m4a,3gp,3g2,mj2"
    assert export.ts_seek_shift(info, 3.4) == 0.0


# ------------------------------------------------------------------ the scan
def _scan(monkeypatch, *packets):
    monkeypatch.setattr(probemod, "_run", lambda *a, **k: "\n".join(packets))
    return probemod.scan_keyframes("x")


def test_the_scan_records_where_to_cut(monkeypatch):
    kfs, dts = _scan(monkeypatch, "0.0,-0.2,K__", "0.1,-0.1,___", "0.5,0.1,K__", "0.3,0.2,___", "0.4,0.3,___",
                     "0.9,0.4,___", "0.6,0.5,___", "1.0,0.9,K__", "1.1,1.0,___")
    assert kfs == [0.0, 0.5, 1.0] and dts == {0.0: -0.2, 0.5: 0.1, 1.0: 0.9}
    assert dts.open_cuts == {0.5: pytest.approx(0.35)} and dts.hidden_end is None


@pytest.mark.parametrize("packets", [
    ("0.3,N/A,___", "0.9,0.4,___"),                       # the last leading packet has no dts
    ("0.3,0.2,___", "0.9,N/A,___"),                       # nor the first one after them
    ("0.3,0.2,___", "N/A,0.3,___", "0.9,0.4,___"),        # one that may be leading or not
    ("N/A,N/A,___", "0.3,0.2,___", "0.9,0.4,___"),
])
def test_the_scan_does_not_guess_from_missing_times(monkeypatch, packets):
    kfs, dts = _scan(monkeypatch, "0.0,-0.2,K__", "0.5,0.1,K__", *packets)
    assert kfs == [0.0, 0.5] and dts.open_cuts == {}


def test_a_frame_that_is_hidden_already_needs_no_out_keyframe(monkeypatch):
    _, dts = _scan(monkeypatch, "0.0,-0.2,K__", "1.0,0.80,K__", "0.96,0.84,_D_", "1.12,0.88,___")
    assert dts.open_cuts == {}
    _, dts = _scan(monkeypatch, "0.0,-0.2,K__", "1.0,0.80,K__", "0.92,0.82,___", "0.96,0.84,_D_", "1.12,0.88,___")
    assert dts.open_cuts == {1.0: pytest.approx(0.85)}


def test_copying_an_exported_mp4_before_its_scan_is_done(source, tmp_path):
    src = source("hevc-many")
    a, b = src.info.keyframes[1], src.info.keyframes[3]
    first, again, mkv = (str(tmp_path / n) for n in ("one.mp4", "two.mp4", "two.mkv"))
    run_cut(src.info, a, b, first)
    info = probemod.probe_streams(first)                # no keyframes yet
    job = run_cut(info, info.start_time, info.end_time, again)
    assert hashes(again) == src.wanted(a, b) and job.warning == ""
    job = run_cut(info, info.start_time, info.end_time, mkv)
    assert hashes(mkv)[:-1] == src.wanted(a, b) and job.warning == export.EXTRA_FRAME
    renamed = str(tmp_path / "clip.qt")                 # (known by its contents, not its name)
    shutil.copy(first, renamed)
    info = probemod.probe_streams(renamed)
    run_cut(info, info.start_time, info.end_time, again)
    assert hashes(again) == src.wanted(a, b)
    plain = probemod.probe_streams(src.path)            # nothing hidden: copied as before
    assert not export.has_extra_frame(plain, plain.end_time)


def test_frames_hidden_at_the_start_stay_as_they_were(source, tmp_path, monkeypatch):
    """An MP4 whose edit list begins mid-GOP starts with hidden packets, its first keyframe among them."""
    out = str(tmp_path / "mid.mp4")
    _ffmpeg("-ss", "1.0", "-i", source("closed").path, "-c", "copy", out)
    info = probe(out)
    flags = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=flags", "-of",
                            "csv=p=0", out], capture_output=True, text=True).stdout.split()
    assert flags[0].startswith("KD")
    assert info.keyframes[0] < info.start_time and info.hidden_end is None
    assert len(info.keyframes) == sum(f.startswith("K") for f in flags)
    # several hidden packets at the end are not this app's doing: no keyframe there, nothing else assumed
    kfs, dts = _scan(monkeypatch, "0.0,0.0,K__", "0.1,0.1,___", "0.2,0.2,KD_", "0.3,0.3,_D_")
    assert kfs == [0.0] and dts.hidden_end is None
    kfs, dts = _scan(monkeypatch, "0.0,0.0,KD_", "0.1,0.1,_D_")    # nothing is shown at all: as before
    assert kfs == [0.0] and dts.hidden_end is None


# ------------------------------------------------------------------ opening an exported clip again
def test_cutting_an_exported_mp4_again(source, tmp_path):
    src = source("hevc-many")
    first = str(tmp_path / "first.mp4")
    run_cut(src.info, src.info.keyframes[1], src.info.keyframes[4], first)
    again = Source(first)
    info = again.info
    assert len(again.frames) == 48
    assert len(info.keyframes) == 3 and info.hidden_end is not None         # the hidden one isn't listed
    assert info.hidden_end > again.frames[-1][0] and info.end_time == pytest.approx(info.hidden_end)
    whole, inner = (info.start_time, info.end_time), (info.keyframes[1], info.end_time)
    for a, b in (whole, inner, (info.start_time, info.keyframes[2])):
        for ext in ("mp4", "mov", "mkv", "ts"):
            out = str(tmp_path / f"again.{ext}")
            job = run_cut(info, a, b, out)
            got, want = hashes(out), again.wanted(a, b)
            if ext in ("mp4", "mov"):
                assert got == want and job.warning == "", (a, b, ext)
            else:
                assert got[:-1] == want and job.warning == export.EXTRA_FRAME, (a, b, ext)


def test_a_hidden_last_keyframe_that_no_frame_needs_is_left_out(source, tmp_path):
    """A clip trimmed elsewhere by one frame. The cut ends in front of that frame, so there is
    nothing to hide: hiding the last frame then would lose a wanted one."""
    closed, intra = source("closed"), str(tmp_path / "intra.mov")
    with_b = str(tmp_path / "with_b.mov")
    cmd = build_command(closed.info, closed.info.keyframes[1], closed.info.keyframes[3], with_b, LOSSLESS)
    t = cmd.index("-t") + 1
    cmd[t] = f"{float(cmd[t]) + closed.info.frame_duration / 2:.6f}"         # the Out keyframe gets in
    subprocess.run(cmd, capture_output=True, check=True)
    assert _hide(with_b)
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=160x96:rate=30:duration=1", "-c:v", "mjpeg", "-q:v", "3",
            "-pix_fmt", "yuvj420p", intra)
    boxes = tree(_read(intra))
    assert len(frames(intra)) == 30
    assert replace(box(boxes, b"moov"), b"elst", lambda b: b[:8] + struct.pack(
        ">I", struct.unpack_from(">I", b, 8)[0] * 29 // 30) + b[12:])
    _write(intra, pack(boxes))
    for path, count in ((with_b, 48), (intra, 29)):
        again = Source(path)
        info = again.info
        assert len(again.frames) == count
        assert info.hidden_end is not None or path == intra      # (ffmpeg drops that one by itself)
        assert not export.has_extra_frame(info, info.end_time)
        for ext in ("mov", "mkv"):
            out = str(tmp_path / f"again.{ext}")
            job = run_cut(info, info.start_time, info.end_time, out)
            assert hashes(out) == hashes(path) and job.warning == "", (path, ext)


def test_the_app_opens_an_exported_mp4_at_its_visible_length(source, tmp_path):
    from simplecut.app import MainWindow
    src = source("mpeg2")
    out = str(tmp_path / "clip.mp4")
    run_cut(src.info, src.info.keyframes[1], src.info.keyframes[3], out)
    w = MainWindow()
    try:
        w.open_file(out)
        end = time.time() + 30
        while not (w.info and w.info.keyframes) and time.time() < end:
            APP.processEvents()
            time.sleep(0.01)
        assert w.info.hidden_end is not None and len(w.info.keyframes) == 2 and w.info.open_cuts
        assert w.timeline.end == w.info.end_time == pytest.approx(w.info.hidden_end)
        w.go_end()
        w.set_out()                                # Out on the last frame: through the end
        assert w.mark_out == w.info.end_time and w._cuts_losslessly((w.info.start_time, w.mark_out))
        # marked, or a box put there, while the scan was still running: they end with it as well
        visible = w.info.end_time
        w.info.duration += w.info.frame_duration
        w.mark_out = w.info.end_time
        w.b_fixed.click()
        w.sel_to_end()
        assert w.sel_end > visible + 0.5 * w.info.frame_duration
        w._keyframes_found(*probemod.scan_keyframes(out), w._video_token)
        assert w.mark_out == w.info.end_time == pytest.approx(visible)
        assert w.sel_end <= visible + 0.5 * w.info.frame_duration
        w.b_fixed.click()
        w.info.duration += w.info.frame_duration        # Out set on the last frame shown
        w.mark_out = visible - w.info.frame_duration
        w._keyframes_found(*probemod.scan_keyframes(out), w._video_token)
        assert w.mark_out == w.info.end_time
    finally:
        w.close()
        w.deleteLater()
        APP.processEvents()


# ------------------------------------------------------------------ mp4edit
CONTAINERS = (b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts")


def tree(b, a=0, e=None):
    """[[type, contents]], the contents of a container box again as such a list."""
    out, e = [], len(b) if e is None else e
    while a < e:
        size, kind = struct.unpack(">I4s", b[a:a + 8])
        out.append([kind, tree(b, a + 8, a + size) if kind in CONTAINERS else b[a + 8:a + size]])
        a += size
    return out


def pack(boxes, big=()):
    """The bytes of a tree(); boxes whose type is in `big` get a 64-bit size."""
    out = b""
    for kind, body in boxes:
        body = pack(body, big) if isinstance(body, list) else body
        out += (struct.pack(">I4sQ", 1, kind, len(body) + 16) if kind in big
                else struct.pack(">I4s", len(body) + 8, kind)) + body
    return out


def box(boxes, *path):
    for kind, body in boxes:
        if kind == path[0]:
            return body if len(path) == 1 else box(body, *path[1:])
    return None


def replace(boxes, kind, change):
    """Change the contents of the first box of that type; a (type, contents) result renames it too."""
    for item in boxes:
        if item[0] == kind:
            new = change(item[1])
            item[:] = list(new) if isinstance(new, tuple) else [kind, new]
            return True
        if isinstance(item[1], list) and replace(item[1], kind, change):
            return True
    return False


@pytest.fixture(scope="module")
def raw_cut(source, tmp_path_factory):
    """An MOV cut as ffmpeg leaves it, the Out keyframe visible (moov is last there, so the tests
    can change its size), and the frames it should show."""
    src = source("hevc-many")
    out = str(tmp_path_factory.mktemp("raw") / "raw.mov")
    k = src.info.keyframes
    subprocess.run(build_command(src.info, k[1], k[3], out, LOSSLESS), capture_output=True, check=True)
    want = src.wanted(k[1], k[3])
    assert hashes(out)[:-1] == want
    return _read(out), want


def _hide(path):
    from simplecut.mp4edit import hide_last_frame
    return hide_last_frame(path)


def _durations(data):
    """mvhd's, each tkhd's, and the video's edits as (duration, media time); version 0 boxes."""
    moov = box(tree(data), b"moov")
    tracks = [t for k, t in moov if k == b"trak"]
    elst = next(box(t, b"edts", b"elst") for t in tracks if box(t, b"mdia", b"hdlr")[8:12] == b"vide")
    return (struct.unpack_from(">I", box(moov, b"mvhd"), 16)[0],
            [struct.unpack_from(">I", box(t, b"tkhd"), 20)[0] for t in tracks],
            [struct.unpack_from(">Ii", elst, 8 + 12 * i) for i in range(struct.unpack_from(">I", elst, 4)[0])])


def test_hiding_changes_a_few_header_bytes_and_every_duration(raw_cut, tmp_path):
    data, want = raw_cut
    path = str(tmp_path / "a.mov")
    _write(path, data)
    assert len(hashes(path)) == len(want) + 1
    assert _hide(path)
    new = _read(path)
    assert hashes(path) == want and len(new) == len(data)
    moov = data.index(b"moov") - 4
    assert new[:moov] == data[:moov] and 0 < sum(a != b for a, b in zip(new, data)) <= 12
    (mv0, tk0, el0), (mv1, tk1, el1) = _durations(data), _durations(new)
    assert el1[-1][0] < el0[-1][0] and el1[-1][1] == el0[-1][1] and el1[:-1] == el0[:-1]
    assert tk0[0] == sum(d for d, _ in el0) and tk1[0] == sum(d for d, _ in el1) and tk1[1:] == tk0[1:]
    assert mv0 == max(tk0) and mv1 == max(tk1)
    assert _hide(path) and _read(path) == new           # hidden already: nothing to do


def test_the_edit_never_reaches_the_hidden_frame_on_a_coarse_movie_clock(source, tmp_path):
    """Milliseconds can't hold every frame time: the end is rounded down, or the frame would show."""
    src = source("hevc-many")
    info, out = src.info, str(tmp_path / "ms.mp4")
    start, uneven = info.keyframes[1], 0
    for out_kf in info.keyframes[2:5]:
        cmd = build_command(info, start, out_kf, out, LOSSLESS)
        _ffmpeg(*cmd[2:-1], "-movie_timescale", "1000", out)
        assert _hide(out)
        assert hashes(out) == src.wanted(start, out_kf)
        uneven += abs((out_kf - start) * 1000 - round((out_kf - start) * 1000)) > 0.1
    assert uneven


def _to_v1(moov):
    """Turn the headers into their 64-bit (version 1) forms."""
    def times(b):     # mvhd and mdhd: created, modified, scale, duration
        return b"\1" + b[1:4] + struct.pack(">QQIQ", *struct.unpack(">IIII", b[4:20])) + b[20:]

    def tkhd(b):
        return b"\1" + b[1:4] + struct.pack(">QQIIQ", *struct.unpack(">IIIII", b[4:24])) + b[24:]

    def elst(b):
        n = struct.unpack(">I", b[4:8])[0]
        return b"\1" + b[1:8] + b"".join(struct.pack(">Qqi", *struct.unpack_from(">Iii", b, 8 + 12 * i))
                                         for i in range(n))
    assert replace(moov, b"mvhd", times)
    for kind, trak in moov:
        if kind == b"trak":
            assert replace(trak, b"tkhd", tkhd) and replace(trak, b"mdhd", times) and replace(trak, b"elst", elst)


def test_64_bit_boxes(raw_cut, tmp_path):
    """ffmpeg writes version 1 boxes for clips of more than a few minutes."""
    data, want = raw_cut
    boxes = tree(data)
    _to_v1(box(boxes, b"moov"))
    path = str(tmp_path / "v1.mov")
    old = pack(boxes, big=(b"moov", b"trak", b"elst", b"stts"))
    _write(path, old)
    assert hashes(path)[:-1] == want                    # (it is still the same clip)
    assert _hide(path) and hashes(path) == want
    new = _read(path)
    moov = data.index(b"moov") - 4
    assert len(new) == len(old) and new[:moov] == old[:moov]
    assert sum(a != b for a, b in zip(new, old)) <= 12


def _edit(which, **new):
    def change(b):
        at = 8 + 12 * (which % struct.unpack(">I", b[4:8])[0])
        e = dict(zip(("dur", "start", "rate"), struct.unpack_from(">Iii", b, at))) | new
        return b[:at] + struct.pack(">Iii", e["dur"], e["start"], e["rate"]) + b[at + 12:]
    return change


def _drop(kind):
    return lambda moov: replace(moov, kind, lambda b: (b"free", pack(b) if isinstance(b, list) else b))


def _before_last(moov):
    """When the last frame but one is shown, on the video track's clock."""
    from simplecut import mp4edit
    b = pack(next(t for k, t in moov if k == b"trak" and box(t, b"mdia", b"hdlr")[8:12] == b"vide"))
    stbl = mp4edit._find(b, (0, len(b)), b"mdia", b"minf", b"stbl")
    n = mp4edit._get(b, mp4edit._find(b, stbl, b"stsz"), 8, "I")
    steps = mp4edit._per_sample(b, mp4edit._find(b, stbl, b"stts"), ">u4", n)
    shown = steps.cumsum() - steps + mp4edit._per_sample(b, mp4edit._find(b, stbl, b"ctts"), ">i4", n)
    return int(sorted(shown)[-2])


REFUSED = {
    "no edit list": _drop(b"elst"),
    "no edts": _drop(b"edts"),
    "two normal edits": lambda m: replace(m, b"elst", _edit(0, start=0)),
    "another speed": lambda m: replace(m, b"elst", _edit(1, rate=0x20000)),
    "a frozen edit": lambda m: replace(m, b"elst", _edit(1, rate=0)),
    "an edit that starts past the end": lambda m: replace(m, b"elst", _edit(1, start=2 ** 30)),
    "an edit that ends earlier": lambda m: replace(m, b"elst", _edit(1, dur=5)),
    "an unknown elst version": lambda m: replace(m, b"elst", lambda b: b"\2" + b[1:]),
    "no ctts": _drop(b"ctts"),
    "no stts": _drop(b"stts"),
    "no stsz": _drop(b"stsz"),
    "an unknown ctts version": lambda m: replace(m, b"ctts", lambda b: b"\2" + b[1:]),
    "a short stsz": lambda m: replace(m, b"stsz", lambda b: b[:-4]),
    "no other frame in the edit": lambda m: replace(m, b"elst", _edit(1, start=_before_last(m) + 1)),
    "a short ctts": lambda m: replace(m, b"ctts", lambda b: b[:-8]),
    "another number of samples": lambda m: replace(m, b"stts", lambda b: b[:8] + struct.pack(">I", 7) + b[12:]),
    "a last frame that is no keyframe": lambda m: replace(m, b"stss", lambda b: b[:4] + struct.pack(">II", 1, 1)),
    "movie fragments": lambda m: m.append([b"mvex", b""]) or True,
    "no mvhd": _drop(b"mvhd"),
    "two mvhd": lambda m: m.append([b"mvhd", box(m, b"mvhd")]) or True,
    "two video tracks": lambda m: m.append([b"trak", box(m, b"trak")]) or True,
    "no video track": lambda m: replace(m, b"hdlr", lambda b: b[:8] + b"soun" + b[12:]),
}


@pytest.mark.parametrize("why", list(REFUSED))
def test_what_is_not_understood_is_left_alone(raw_cut, tmp_path, why):
    boxes = tree(raw_cut[0])
    assert REFUSED[why](box(boxes, b"moov"))
    path, odd = str(tmp_path / "odd.mov"), pack(boxes)
    assert odd != raw_cut[0]
    _write(path, odd)
    assert _hide(path) is False and _read(path) == odd


def test_damaged_and_other_files_are_left_alone(source, raw_cut, tmp_path):
    data, _ = raw_cut
    moov = data.index(b"moov") - 4
    path = str(tmp_path / "x.mov")
    bad = [b"", b"\0" * 7, b"not a video at all, just text", data[:moov], data[:moov + 4], data[:moov + 300],
           data[:-1], data + data[moov:], data + struct.pack(">I4s", 8, b"moof"),
           _read(source("hevc-many", "mkv").path)]
    for i, b in enumerate(bad):
        _write(path, b)
        assert _hide(path) is False and _read(path) == b, i
    rnd = random.Random(5)
    for i in range(300):      # random damage in the headers: refused or done, never an error
        b = bytearray(data)
        for _ in range(rnd.choice((1, 2, 8))):
            b[rnd.randrange(moov, len(b))] = rnd.choice((0, 1, 255, rnd.randrange(256)))
        _write(path, bytes(b))
        done, after = _hide(path), _read(path)
        assert len(after) == len(b) and after[:moov] == b[:moov] and (done or after == b), i
    assert _hide(str(tmp_path / "missing.mp4")) is False and not (tmp_path / "missing.mp4").exists()
    frag, closed = str(tmp_path / "frag.mp4"), str(tmp_path / "closed.mp4")
    _ffmpeg("-i", source("hevc-many").path, "-c", "copy", "-movflags", "frag_keyframe+empty_moov", frag)
    shutil.copy(source("closed").path, closed)          # (its last frame is a normal one)
    for p in (frag, closed):
        before = _read(p)
        assert _hide(p) is False and _read(p) == before


def test_a_failed_write_puts_the_old_bytes_back(raw_cut, tmp_path, monkeypatch):
    from simplecut import mp4edit
    path = str(tmp_path / "w.mov")
    _write(path, raw_cut[0])
    real, writes = open, []

    class Flaky:     # the disk refuses the third write
        def __init__(self, *a):
            self.f = real(*a)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.f.close()

        def __getattr__(self, name):
            return getattr(self.f, name)

        def write(self, b):
            writes.append(b)
            if len(writes) == 3:
                raise OSError("disk full")
            return self.f.write(b)
    monkeypatch.setattr(mp4edit, "open", Flaky, raising=False)
    assert mp4edit.hide_last_frame(path) is False and len(writes) == 6
    assert _read(path) == raw_cut[0]


def test_putting_the_old_bytes_back_tries_every_field(raw_cut, tmp_path, monkeypatch):
    from simplecut import mp4edit
    path, real, writes = str(tmp_path / "w.mov"), open, []
    _write(path, raw_cut[0])

    def flaky(*a):
        f = real(*a, buffering=0)

        class File:
            __enter__, __exit__ = (lambda s: s), (lambda s, *x: f.close())
            seek, read, flush = staticmethod(f.seek), staticmethod(f.read), staticmethod(f.flush)

            @staticmethod
            def write(b):
                writes.append(b)
                if len(writes) in (3, 4):        # the last change, and the first field put back
                    raise OSError("gone for a moment")
                return f.write(b)
        return File()
    monkeypatch.setattr(mp4edit, "open", flaky, raising=False)
    assert mp4edit.hide_last_frame(path) is False and len(writes) == 6
    (_, _, el0), (_, _, el1) = _durations(raw_cut[0]), _durations(_read(path))
    assert el1 == el0 and len(hashes(path)) == len(raw_cut[1]) + 1     # the clip still plays in full


def test_a_cover_picture_is_no_second_video_track(source, raw_cut, tmp_path):
    raw, cover, out, two = (str(tmp_path / n) for n in ("raw.mov", "cover.mov", "with.mov", "two.mov"))
    _write(raw, raw_cut[0])
    _ffmpeg("-f", "lavfi", "-i", "color=red:size=64x64:rate=1:duration=1", "-c:v", "mjpeg", "-pix_fmt", "yuvj420p",
            cover)
    _ffmpeg("-i", raw, "-i", cover, "-map", "0", "-map", "1", "-c", "copy", out)
    assert hashes(out)[:-1] == raw_cut[1]
    assert _hide(out) and hashes(out) == raw_cut[1]
    _ffmpeg("-i", source("hevc-many").path, "-i", raw, "-map", "0:v", "-map", "1:v", "-c", "copy", two)
    assert _hide(two) is False                          # two real ones: which is meant?


# ------------------------------------------------------------------ the job, the batch and the dialog
def test_the_frame_is_hidden_before_finished_also_after_the_second_command(source, tmp_path, monkeypatch):
    srt = tmp_path / "s.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:03,000\nhello\n")
    path = str(tmp_path / "subs.mkv")
    _ffmpeg("-i", source("hevc-many", "mkv").path, "-i", str(srt), "-map", "0", "-map", "1", "-c", "copy",
            "-c:s", "ass", path)
    src = Source(path)
    a, b = src.info.keyframes[1], src.info.keyframes[3]
    out = str(tmp_path / "cut.mp4")
    job = make_export_job(src.info, a, b, out, LOSSLESS)
    seen = []
    job.finished.connect(lambda ok, log: seen.append((ok, hashes(out), job.warning)))
    assert _run_job(job, timeout=60) and job._attempt == 1       # MP4 can't hold ASS subtitles
    assert seen == [(True, src.wanted(a, b), export.TRACKS_DROPPED)]
    # both things to say: it can't be hidden, and a track was left out
    monkeypatch.setattr(export, "hide_last_frame", lambda p: False)
    job = run_cut(src.info, a, b, out)
    assert job.warning == f"{export.TRACKS_DROPPED} {export.EXTRA_FRAME}"


def test_the_job_finishes_the_file_only_when_ffmpeg_succeeded():
    py, calls = sys.executable, []

    def finish():
        calls.append(1)
        return "note"
    job = ExportJob([py, "-c", "pass"], 1.0, finish=finish)
    assert _run_job(job)[0][0] is True and calls == [1] and job.warning == "note"
    job = ExportJob([[py, "-c", "import sys; sys.exit(3)"]] * 2, 1.0, finish=finish)
    assert _run_job(job)[0][0] is False and calls == [1] and job.warning == ""
    job = ExportJob([py, "-c", "import time; time.sleep(30)"], 1.0, finish=finish)
    got = []
    job.finished.connect(lambda ok, log: got.append(ok))
    job.start()
    assert job.proc.waitForStarted(10000)
    job.cancel()
    assert job.wait() and got == [False] and calls == [1]


def test_the_batch_says_so_next_to_the_saved_clip(source, tmp_path):
    from simplecut.cliplist import BatchExport, ClipEntry, ClipList, ClipListPanel, DONE
    src = source("hevc-many", "ts")
    k = src.info.keyframes
    clips = ClipList.load(src.path)
    entry = ClipEntry(k[1], k[3])
    clips.entries.append(entry)
    batch, done = BatchExport(), []
    batch.finished.connect(lambda *a: done.append(a))
    batch.add(src.info, clips, [entry], ExportSettings(), True, str(tmp_path))
    end = time.time() + 60
    while not done and time.time() < end:
        APP.processEvents()
        time.sleep(0.01)
    assert done == [(1, 0, False)] and entry.status == DONE and entry.error == export.EXTRA_FRAME
    assert hashes(entry.out_path) == src.wanted(k[1], k[3] + 0.01)
    panel = ClipListPanel()
    try:
        panel.set_clips([entry])
        item = panel.tree.topLevelItem(0)
        tips = [item.toolTip(c) for c in range(panel.tree.columnCount())]
        assert any(f"Saved: {entry.out_path}\n{export.EXTRA_FRAME}" in t for t in tips)
        assert not any("Failed" in t for t in tips)
    finally:
        panel.deleteLater()


def test_the_dialog_note_follows_the_output_name(source, tmp_path):
    from simplecut.app import ExportDialog
    info = source("hevc-many", "mkv").info
    dlg = ExportDialog(info, info.keyframes[1], info.keyframes[3], lossless_ok=True)
    try:
        note = dlg.extra_note
        dlg.rb_lossless.setChecked(True)
        assert note.objectName() == "note" and dlg.out_path.text().endswith(".mkv") and not note.isHidden()
        for name, shown in (("a.mp4", False), ("a.ts", True), ("A.MOV", False), ("a.mp4.mkv", True), ("a", True)):
            dlg.out_path.setText(str(tmp_path / name))
            assert note.isHidden() is not shown, name
        dlg.rb_nvenc.setChecked(True)
        dlg.out_path.setText(str(tmp_path / "a.mkv"))
        assert note.isHidden()                          # a re-encode ends exactly
    finally:
        dlg.deleteLater()
    dlg = ExportDialog(info, info.keyframes[1], info.end_time, lossless_ok=True)     # nothing extra at the end
    try:
        dlg.rb_lossless.setChecked(True)
        assert dlg.out_path.text().endswith(".mkv") and dlg.extra_note.isHidden()
    finally:
        dlg.deleteLater()
