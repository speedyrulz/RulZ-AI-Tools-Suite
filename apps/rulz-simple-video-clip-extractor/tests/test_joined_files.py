"""Recordings joined into one .ts, .m2ts, .mpg or .vob: the clock jumps at the join (it starts over, or
is far ahead). The scan notes that, the app offers a copy with one continuous clock (joins.py) and opens
it; the original is never changed.

Run with:  python -m pytest tests   (from the app folder, inside its .venv).
Small joined files are made with ffmpeg; nothing here touches a GPU.
"""
import hashlib
import os
import shutil
import subprocess
import time

import pytest

from test_core import APP, _run_job  # noqa: F401  (sets up Qt, the settings file and sys.path)
from test_open_gop_cuts import _ffmpeg, frames, hashes  # noqa: E402
from test_reencode_seek import cpu_encoder, run  # noqa: E402

from simplecut import app as appmod, joins  # noqa: E402
from simplecut.export import ExportJob, ExportSettings, build_command  # noqa: E402
from simplecut.probe import have_ffmpeg, probe, scan_keyframes  # noqa: E402

pytestmark = pytest.mark.skipif(not have_ffmpeg(), reason="ffmpeg/ffprobe not on PATH")

NVENC = ExportSettings(mode="nvenc", fps=None)
MPEG2 = ["-c:v", "mpeg2video", "-g", "15", "-bf", "2", "-q:v", "3"]
OPEN_GOP = ["-c:v", "libx264", "-g", "24", "-bf", "3", "-x264-params", "open-gop=1:b-adapt=0:scenecut=0"]
HEVC = ["-c:v", "libx265", "-x265-params", "log-level=error:keyint=30:min-keyint=30:bframes=4"]
BASES = (500, 3000, 1500)      # the pitch each part's sound starts at; it rises by 1000 Hz a second
PART = 4                       # seconds of a part
FRAMES = 30 * PART


def make_part(folder, n, enc, ext, sound, seconds=PART, offset=0, size="160x96", fmt=None, videos=1,
              delay=0.0, shorts=None):
    """The bytes of one recording: `seconds` of picture (flipped differently per part, so every picture
    of a joined file is told apart) and a sound track per entry of `sound` (codec, extra arguments). The
    sound starts `delay` seconds late; shorts maps a sound track to the seconds it runs for."""
    out = os.path.join(folder, f"part.{ext}")
    cmd = ["-f", "lavfi", "-i", f"testsrc2=size={size}:rate=30:duration={seconds}"]
    for k in range(len(sound)):
        length = (shorts or {}).get(k, seconds - delay)
        cmd += ["-f", "lavfi", "-i", f"aevalsrc='0.5*sin(2*PI*({BASES[n % 3] + 100 * k}*t+500*t*t))':s=48000:d={length}"]
    maps = ["-map", "0:v"] * videos + sum([["-map", f"{k + 1}:a"] for k in range(len(sound))], [])
    codecs = sum([[f"-c:a:{k}", codec, *more] for k, (codec, more) in enumerate(sound)], [])
    if delay:
        codecs += ["-af", f"adelay={int(delay * 1000)}:all=1"]
    _ffmpeg(*cmd, *maps, "-vf", ["null", "hflip", "vflip"][n % 3], *enc, "-pix_fmt", "yuv420p", *codecs,
            "-ac", "2", "-output_ts_offset", str(offset), *(["-f", fmt] if fmt else []), out)
    with open(out, "rb") as f:
        return f.read()


class Sample:
    def __init__(self, path, parts):
        self.path, self.parts = path, parts
        self.frames = frames(path)


# name: (container, encoder, sound, [(seconds, offset, has sound)], recordings the plan should find, options)
MP2 = [("mp2", [])]
AAC = [("aac", [])]
AC3 = [("ac3", [])]
SAMPLES = {
    "back.mpg": ("mpg", MPEG2, MP2, [(PART, 0, 1), (PART, 0, 1)], 2, {}),
    "back.ts": ("ts", MPEG2, MP2, [(PART, 0, 1), (PART, 0, 1)], 2, {}),
    "ahead.mpg": ("mpg", MPEG2, MP2, [(PART, 0, 1), (PART, 30, 1)], 2, {}),
    "ahead.ts": ("ts", MPEG2, MP2, [(PART, 0, 1), (PART, 30, 1)], 2, {}),
    "three.ts": ("ts", MPEG2, MP2, [(PART, 0, 1), (PART, 20, 1), (PART, 50, 1)], 3, {}),
    "three.mpg": ("mpg", MPEG2, MP2, [(PART, 30, 1), (PART, 0, 1), (PART, 0, 1)], 3, {}),
    "open.ts": ("ts", OPEN_GOP, AAC, [(PART, 0, 1), (PART, 0, 1)], 2, {}),
    "hevc.ts": ("ts", HEVC, AC3, [(PART, 0, 1), (PART, 30, 1)], 2, {"needs": "libx265"}),
    "mute-last.ts": ("ts", OPEN_GOP, AAC, [(PART, 0, 1), (PART, 0, 0)], 2, {}),
    "mute-first.ts": ("ts", OPEN_GOP, AAC, [(PART, 0, 0), (PART, 0, 1)], 2, {}),
    "cut-off.ts": ("ts", OPEN_GOP, AAC, [(PART, 0, 1), (PART, 0, 1)], 2, {"cut": 0.7}),
    "cut-off.mpg": ("mpg", MPEG2, MP2, [(PART, 0, 1), (PART, 0, 1)], 2, {"cut": 0.7}),
    "two-sounds.vob": ("vob", MPEG2, AC3 * 2, [(PART, 0, 1), (PART, 0, 1)], 2, {}),
    "two-pictures.ts": ("ts", OPEN_GOP, AAC, [(PART, 0, 1), (PART, 0, 1)], 2, {"videos": 2}),
    "pcm16.vob": ("vob", MPEG2, [("pcm_dvd", ["-sample_fmt", "s16"])], [(PART, 0, 1), (PART, 0, 1)], 2,
                  {"size": "720x480", "fmt": "dvd", "converted": "pcm_s16le"}),
    "pcm24.vob": ("vob", MPEG2, [("pcm_dvd", ["-sample_fmt", "s32"])], [(PART, 0, 1), (PART, 0, 1)], 2,
                  {"size": "720x480", "fmt": "dvd", "converted": "pcm_s24le"}),
    # (parts of 6 s: a part that starts over lands more than 5 s from where the one before ended)
    "pcm-cut.vob": ("vob", MPEG2, [("pcm_dvd", ["-sample_fmt", "s16"])], [(PART, 0, 1), (PART, 0, 1)], 2,
                    {"size": "720x480", "fmt": "dvd", "converted": "pcm_s16le", "cut": 0.7}),
    "pcm-mute-middle.vob": ("vob", MPEG2, [("pcm_dvd", ["-sample_fmt", "s16"])],
                            [(6, 0, 1), (6, 0, 0), (6, 0, 1)], 3,
                            {"size": "720x480", "fmt": "dvd", "converted": "pcm_s16le"}),
    "bluray.m2ts": ("m2ts", OPEN_GOP, [("pcm_bluray", ["-sample_fmt", "s16"])], [(PART, 0, 1), (PART, 0, 1)], 2,
                    {"fmt": "mpegts", "converted": "pcm_s16le"}),
    # sound that does not fill its part (the sound of part 1 ends early, part 2 starts at clock 1 or 2, so its
    # sound goes on smoothly from where part 1's ended), a part without sound between two with, sound that
    # starts late, one of two sound tracks that ends early
    "early-1.ts": ("ts", OPEN_GOP, AAC, [(3, 0, 1), (3, 1, 1)], 2, {"short": {0: {0: 1.0}}}),
    "early-2.ts": ("ts", OPEN_GOP, AAC, [(3, 0, 1), (3, 2, 1)], 2, {"short": {0: {0: 1.0}}}),
    "early-1.mpg": ("mpg", MPEG2, MP2, [(3, 0, 1), (3, 1, 1)], 2, {"short": {0: {0: 0.5}}}),
    "early-2.mpg": ("mpg", MPEG2, MP2, [(3, 0, 1), (3, 2, 1)], 2, {"short": {0: {0: 1.0}}}),
    "mute-mid.ts": ("ts", OPEN_GOP, AAC, [(3, 0, 1), (3, 0, 0), (3, 0, 1)], 3, {}),
    "mute-mid.mpg": ("mpg", MPEG2, MP2, [(3, 0, 1), (3, 0, 0), (3, 0, 1)], 3, {}),
    "late.ts": ("ts", OPEN_GOP, AAC, [(3, 0, 1), (4, 0, 1)], 2, {"late": {1: 2.0}}),
    "late.mpg": ("mpg", MPEG2, MP2, [(3, 0, 1), (4, 0, 1)], 2, {"late": {1: 2.0}}),
    "short-track.ts": ("ts", OPEN_GOP, AAC * 2, [(3, 0, 1), (3, 1, 1)], 2, {"short": {0: {1: 1.0}}}),
    "short-track.vob": ("vob", MPEG2, AC3 * 2, [(3, 0, 1), (3, 2, 1)], 2, {"short": {0: {1: 1.0}}}),
    # no offer: what looks like a join but is not
    "gap5.ts": ("ts", OPEN_GOP, AAC, [(PART, 0, 1), (PART, 9, 1)], 1, {}),             # 5 s of nothing between
    "wrap.ts": ("ts", OPEN_GOP, AAC, [(2 * PART, 95439, 1)], 1, {}),                   # the 33-bit clock wraps
    "wrap.mpg": ("mpg", MPEG2, MP2, [(2 * PART, 95439, 1)], 1, {}),
}


def make_gap(folder, ext, enc, sound_codec, name):
    """One recording whose picture has a hole of 12 s (the camera was covered, the signal lost) while the
    sound goes on: the picture's clock jumps ahead by 12 s, the sound's does not."""
    pictures = b"".join(make_part(folder, n, enc, ext, [], 2, offset) for n, offset in enumerate((0, 14)))
    with open(os.path.join(folder, "gap-v." + ext), "wb") as f:
        f.write(pictures)
    sound = os.path.join(folder, "gap-a." + ext)
    _ffmpeg("-f", "lavfi", "-i", "aevalsrc='0.5*sin(2*PI*(500*t+500*t*t))':s=48000:d=16", "-c:a", sound_codec, "-ac", "2", sound)
    path = os.path.join(folder, name)
    # (written packet by packet in the order of the clock, as a recorder does: ffmpeg itself would write the sound
    # of the whole gap before the picture that follows it)
    import av
    with av.open(os.path.join(folder, "gap-v." + ext)) as pic, av.open(sound) as snd, \
            av.open(path, "w", format="mpegts" if ext == "ts" else "mpeg") as out:
        made = {0: out.add_stream_from_template(pic.streams.video[0]), 1: out.add_stream_from_template(snd.streams.audio[0])}
        packets = [(float(p.dts * p.time_base), k, p) for k, c in ((0, pic), (1, snd)) for p in c.demux() if p.dts is not None]
        for _, k, packet in sorted(packets, key=lambda x: x[:2]):
            packet.stream = made[k]
            out.mux(packet)
    return path


@pytest.fixture(scope="module")
def gap(tmp_path_factory):
    folder = str(tmp_path_factory.mktemp("gaps"))
    return {"ts": make_gap(folder, "ts", OPEN_GOP, "aac", "gap12.ts"),
            "mpg": make_gap(folder, "mpg", MPEG2, "mp2", "gap12.mpg")}


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    folder, made = str(tmp_path_factory.mktemp("joined")), {}
    encoders = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout

    def get(name) -> Sample:
        if name not in made:
            ext, enc, sound, parts, count, opt = SAMPLES[name]
            if "needs" in opt and f" {opt['needs']} " not in encoders:
                pytest.skip(f"no {opt['needs']} in this ffmpeg")
            data = b""
            for n, (seconds, offset, has_sound) in enumerate(parts):
                piece = make_part(folder, n, enc, ext, sound if has_sound else [], seconds, offset,
                                  opt.get("size", "160x96"), opt.get("fmt"), opt.get("videos", 1),
                                  opt.get("late", {}).get(n, 0.0), opt.get("short", {}).get(n))
                if n == 0 and "cut" in opt and len(parts) > 1:
                    piece = piece[:int(len(piece) * opt["cut"])]
                data += piece
            path = os.path.join(folder, name)
            with open(path, "wb") as f:
                f.write(data)
            made[name] = Sample(path, count)
        return made[name]
    return get


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def make_copy(path, out):
    """The fixed copy of `path` written the way the app does (joins.command), returning its plan."""
    plan = joins.analyse(path)
    for cmd in joins.commands(path, str(out), plan):           # (the second one only if the first fails)
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0:
            break
    assert r.returncode == 0, r.stderr[-600:]
    assert joins.compare(plan, joins.listing(str(out))) == ""      # (the time of every packet)
    return plan


JOINED = [n for n, v in SAMPLES.items() if v[4] > 1]
STEADY = [n for n, v in SAMPLES.items() if v[4] == 1]


# ------------------------------------------------------------------ the scan notes a jump
@pytest.mark.parametrize("name", JOINED + STEADY)
def test_the_scan_notes_a_jump_of_the_clock(sample, name):
    src = sample(name)
    # (the picture track's clock is what is noted: the same with and without the clock check, and in
    # the info the app keeps)
    for clock in (False, True):
        kfs = scan_keyframes(src.path, clock=clock)[1]
        assert kfs.clock_jumps is (src.parts > 1), (name, clock)
    assert probe(src.path).clock_jumps is (src.parts > 1)


def test_a_clock_jump_changes_no_export_command(sample):
    info = probe(sample("back.mpg").path)
    assert info.clock_jumps
    for s in (NVENC, ExportSettings(mode="lossless"), ExportSettings(mode="nvenc", audio="none", fps="24")):
        a = build_command(info, info.keyframes[2], info.keyframes[4], "o.mkv", s)
        info.clock_jumps = False
        assert build_command(info, info.keyframes[2], info.keyframes[4], "o.mkv", s) == a
        info.clock_jumps = True


# ------------------------------------------------------------------ the plan
@pytest.mark.parametrize("name", JOINED + STEADY)
def test_the_parts_of_a_joined_file_are_found(sample, name):
    src = sample(name)
    plan = joins.analyse(src.path)
    assert plan.parts == src.parts, (name, plan.runs)
    assert plan.video is not None and plan.duration > 0


def test_a_long_silence_in_the_sound_is_no_join(tmp_path):
    """The sound stops for 12 s while the picture runs on: the sound's clock jumps ahead by more than 10 s,
    but it lands where the picture is, so it is the same recording."""
    folder = str(tmp_path)
    first = make_part(folder, 0, OPEN_GOP, "ts", [], 16)
    with open(tmp_path / "v.ts", "wb") as f:
        f.write(first)
    sound = b""
    for seconds, offset in ((2, 0), (2, 14)):
        _ffmpeg("-f", "lavfi", "-i", f"sine=frequency=500:sample_rate=48000:duration={seconds}", "-c:a", "aac",
                "-output_ts_offset", str(offset), str(tmp_path / "a.ts"))
        sound += (tmp_path / "a.ts").read_bytes()
    (tmp_path / "s.ts").write_bytes(sound)
    path = str(tmp_path / "silence.ts")
    # (-copyts: without it ffmpeg itself closes a gap of more than 10 s in what it copies)
    _ffmpeg("-copyts", "-i", str(tmp_path / "v.ts"), "-i", str(tmp_path / "s.ts"), "-map", "0:v", "-map", "1:a", "-c", "copy", path)
    rows = joins.listing(path)
    audio = [r.dts if r.dts is not None else r.pts for r in rows if r.kind == "audio"]
    assert max(b - a for a, b in zip(audio, audio[1:])) > 10          # (the silence is there)
    plan = joins.plan(rows)
    assert plan.parts == 1 and not probe(path).clock_jumps


@pytest.mark.parametrize("ext", ["ts", "mpg"])
def test_a_gap_in_the_picture_while_the_sound_goes_on_is_one_recording(gap, ext):
    """The picture's clock jumps ahead by 12 s but the sound plays on through it: the camera was covered,
    nothing was joined. (Taking it for a join would cut the sound in two, and a copy would put it out of
    step.)"""
    path = gap[ext]
    rows = joins.listing(path)
    pics = [r.dts if r.dts is not None else r.pts for r in rows if r.kind == "video"]
    assert max(b - a for a, b in zip(pics, pics[1:])) > 10               # (the hole is there)
    assert probe(path).clock_jumps                                         # so the scan looks twice
    plan = joins.plan(rows)
    assert plan.parts == 1 and not plan.unsure and not plan.pauses


def test_the_shift_is_the_same_for_picture_and_sound(sample):
    plan = joins.analyse(sample("three.ts").path)
    shifts = {s: [round(x, 3) for _, x in runs] for s, runs in plan.runs.items()}
    assert len(set(map(tuple, shifts.values()))) == 1, shifts


# ------------------------------------------------------------------ the copy
@pytest.mark.parametrize("name", JOINED)
def test_the_copy_has_the_same_pictures_in_one_continuous_clock(sample, tmp_path, name):
    src = sample(name)
    out = tmp_path / "copy.mkv"
    plan = make_copy(src.path, out)
    again = frames(str(out))
    assert [h for _, h in again] == [h for _, h in src.frames]          # every picture, in order
    times = [t for t, _ in again]
    steps = [b - a for a, b in zip(times, times[1:])]
    assert min(steps) > 0 and max(steps) <= 0.15, (min(steps), max(steps))   # going up, no hole at a join
    assert probe(str(out)).clock_jumps is False
    streams = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,codec_name", "-of",
                              "csv=p=0", str(out)], capture_output=True, text=True).stdout.split()
    assert [s.split(",")[1] for s in streams].count("video") == 1
    assert len(streams) == 1 + len(plan.sound)           # the first picture track and the sound tracks, no more


@pytest.mark.parametrize("name", ["pcm16.vob", "pcm24.vob", "bluray.m2ts", "pcm-cut.vob", "pcm-mute-middle.vob"])
def test_sound_matroska_cannot_hold_is_converted_without_loss(sample, tmp_path, name):
    src = sample(name)
    plan = joins.analyse(src.path)
    want = SAMPLES[name][5]["converted"]
    assert [t.converted_to for t in plan.tracks.values()] == [want]
    cmd = joins.command(src.path, str(tmp_path / "c.mkv"), plan)
    assert cmd[cmd.index("-c:a:0") + 1] == want
    make_copy(src.path, tmp_path / "c.mkv")
    codecs = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_name",
                             "-of", "csv=p=0", str(tmp_path / "c.mkv")], capture_output=True, text=True).stdout.strip()
    assert codecs == want



def test_only_pcm_dvd_and_pcm_bluray_are_converted_and_by_their_depth():
    t = joins.Track
    assert t(1, "pcm_dvd", "s16", 16).converted_to == "pcm_s16le"
    assert t(1, "pcm_dvd", "s32", 24).converted_to == "pcm_s24le"
    assert t(1, "pcm_dvd", "s32", 20).converted_to == "pcm_s24le"
    assert t(1, "pcm_bluray", "s16", 0).converted_to == "pcm_s16le"       # (no depth given: by the sample format)
    assert t(1, "pcm_bluray", "s32", 0).converted_to == "pcm_s24le"
    for codec in ("ac3", "mp2", "aac", "pcm_s16le", "dts", "truehd"):
        assert t(1, codec).converted_to is None


def test_only_the_converted_track_gets_a_codec_of_its_own():
    plan = joins.Plan({0: [(0, 0.0)], 1: [(0, 0.0)], 2: [(0, 0.0)]}, 1.0, 0, [1, 2],
                      tracks={1: joins.Track(1, "ac3"), 2: joins.Track(2, "pcm_dvd", "s16", 16)})
    cmd = joins.command("in.vob", "out.mkv", plan)
    assert [c for c in cmd if c.startswith("-c:a:")] == ["-c:a:1"] and cmd[cmd.index("-c:a:1") + 1] == "pcm_s16le"
    assert "-stats_period" in cmd and cmd[cmd.index("-stats_period") + 1] == "0.1"
    assert cmd[-1] == "out.mkv" and cmd.count("-map") == 3


def sound_lag(path, parts):
    """How late the sound is against the picture in each part of a copy, in seconds. Every part's sound
    starts at its own pitch BASES[n] and rises by 1000 Hz a second, so a piece of sound tells where it was
    in its own recording; the picture n of a part was n/30 s into it. Each part starts at some time of the
    copy (found from the sound, and from the pictures): the difference is the lag. It is a little more
    than 0 (an encoder's delay) and must be the same in every part. (The pitch is read frame by frame at
    the time stored with each frame: decoding through a resampler would close up a gap of less than
    0.1 s between sound packets and hide the very thing looked for.)"""
    import av
    import numpy as np
    heard = []                                              # (time, pitch Hz) of each sound frame
    with av.open(path) as c:
        for f in c.decode(audio=0):
            x = (f.to_ndarray()[0] if f.format.is_planar else f.to_ndarray()[0][::len(f.layout.channels)]).astype(float)
            up = [i + a / (a - b) for i, (a, b) in enumerate(zip(x, x[1:])) if a < 0 <= b]
            if len(up) > 3:
                heard.append((f.time + f.samples / f.sample_rate / 2, (len(up) - 1) * f.sample_rate / (up[-1] - up[0])))
    drops = [i for i in range(3, len(heard)) if heard[i][1] < heard[i - 1][1] - 500]    # where a part ends
    cuts = [0] + [i for k, i in enumerate(drops) if k == 0 or i > drops[k - 1] + 2] + [len(heard)]
    assert len(cuts) == parts + 1, cuts
    times = [t for t, _ in frames(path)]
    lag = []
    for n in range(parts):
        mine = heard[cuts[n] + 3:cuts[n + 1] - 3]      # (the frames at each end hold two parts, or the encoder's delay)
        by_sound = float(np.median([t - (hz - BASES[n]) / 1000 for t, hz in mine]))
        by_picture = float(np.median([times[n * FRAMES + k] - k / 30 for k in range(FRAMES)]))
        lag.append(by_sound - by_picture)
    return lag


@pytest.mark.parametrize("name", ["back.ts", "ahead.mpg", "three.ts", "open.ts", "hevc.ts"])
def test_the_sound_stays_with_its_picture_before_and_after_the_join(sample, tmp_path, name):
    src = sample(name)
    out = tmp_path / "copy.mkv"
    make_copy(src.path, out)
    lag = sound_lag(str(out), src.parts)
    print(name, [round(x * 1000) for x in lag])
    assert max(lag) - min(lag) < 0.01 and max(abs(x) for x in lag) < 0.1, lag


def sound_lags(path, track, parts):
    """Like sound_lag, for parts whose sound need not fill them: parts is [(frames of picture, seconds the
    sound starts late, whether this track has sound)] and the result the lag of each part that has some.
    The pieces of sound are told apart by where the pitch stops rising the way a recording's does."""
    import av
    import numpy as np
    heard = []
    with av.open(path) as c:
        for f in c.decode(audio=track):
            x = (f.to_ndarray()[0] if f.format.is_planar else f.to_ndarray()[0][::len(f.layout.channels)]).astype(float)
            up = [i + a / (a - b) for i, (a, b) in enumerate(zip(x, x[1:])) if a < 0 <= b]
            if len(up) > 3:
                heard.append((f.time + f.samples / f.sample_rate / 2, (len(up) - 1) * f.sample_rate / (up[-1] - up[0])))
    pieces = [[heard[0]]]
    for before, now in zip(heard, heard[1:]):
        if abs((now[1] - before[1]) - 1000 * (now[0] - before[0])) > 400:
            pieces.append([])
        pieces[-1].append(now)
    pieces = [p for p in pieces if len(p) > 8]
    sounded = [(n, late) for n, (_, late, has) in enumerate(parts) if has]
    assert len(pieces) == len(sounded), [len(p) for p in pieces]
    times = [t for t, _ in frames(path)]
    first = [sum(f for f, _, _ in parts[:n]) for n in range(len(parts))]
    lag = {}
    for (n, late), piece in zip(sounded, pieces):
        mine = piece[3:-3]
        by_sound = float(np.median([t - (hz - BASES[n] - 100 * track) / 1000 - late for t, hz in mine]))
        by_picture = float(np.median([times[first[n] + k] - k / 30 for k in range(parts[n][0])]))
        lag[n] = by_sound - by_picture
    return lag


# name: [(frames, late, has sound)] of each part's first sound track (and the second's where there is one)
IN_STEP = {
    "early-1.ts": [[(90, 0, 1), (90, 0, 1)]], "early-2.ts": [[(90, 0, 1), (90, 0, 1)]],
    "early-1.mpg": [[(90, 0, 1), (90, 0, 1)]], "early-2.mpg": [[(90, 0, 1), (90, 0, 1)]],
    "mute-mid.ts": [[(90, 0, 1), (90, 0, 0), (90, 0, 1)]],
    "mute-mid.mpg": [[(90, 0, 1), (90, 0, 0), (90, 0, 1)]],
    "late.ts": [[(90, 0, 1), (120, 2.0, 1)]], "late.mpg": [[(90, 0, 1), (120, 2.0, 1)]],
    "short-track.ts": [[(90, 0, 1), (90, 0, 1)], [(90, 0, 1), (90, 0, 1)]],
    "short-track.vob": [[(90, 0, 1), (90, 0, 1)], [(90, 0, 1), (90, 0, 1)]],
}


@pytest.mark.parametrize("name", list(IN_STEP))
def test_sound_that_does_not_fill_its_part_stays_in_its_part(sample, tmp_path, name):
    """The sound of a part ends early, is missing, or starts late: the sound that goes on in the next part
    must not be taken for the part before's (it would play a few seconds early or late, and the copy would
    still have every packet)."""
    src = sample(name)
    plan = joins.analyse(src.path)
    assert plan.parts == src.parts and not plan.unsure
    out = tmp_path / "copy.mkv"
    make_copy(src.path, out)
    for track, parts in enumerate(IN_STEP[name]):
        lag = sound_lags(str(out), track, parts)
        assert max(lag.values()) - min(lag.values()) < 0.01 and max(abs(x) for x in lag.values()) < 0.1, (track, lag)


# Small pictures (several in one packet of the file) and sound with no packets where it is missing, found with
# random files: [(seconds, offset, sound starts at, sound runs for)]. The last picture before a join has no pts
# and ffmpeg makes one up from the next part's clock (a, b); a sound packet is held back until well into the next
# part, behind a clock that ffmpeg may take for one that rolled over (c, d); the sound of a part starts late, where
# the old part's clock had just ended (e, f); sound only in later parts (g).
PATCHY = {
    "a.mpg": [(1, 1, 0, 1), (1, 30, 0, 1), (3, 0, 0, 3)],
    "b.mpg": [(3, 3.3, 1.5, .9), (3, 0, 0, .2), (3, 30, 0, 3), (7, 30, 0, 7)],
    "c.ts": [(7, 500, 0, 7), (4, 0, 2, .2), (12, 3.3, .5, 11.5)],
    "d.ts": [(4, 500, 0, 4), (7, 3.3, 3.5, 3.5), (4, 500, 0, .2)],
    "e.vob": [(1, 0, .5, .5), (3, 1, .5, 2.5)],
    "f.mpg": [(1, 0, 0, .7), (2, 1, .5, .2), (3, 500, 1.5, 1.5)],
    "g.ts": [(4, 0.5, 0, 0), (3, 0, 0, 3), (2, 500, 0, 2)],
    "h.mpg": [(3, 0, 0, 0), (4, 30, 0, 4)],
}


@pytest.mark.parametrize("name", list(PATCHY))
def test_every_packet_of_a_part_moves_with_its_picture(tmp_path, name):
    """Each part is also listed on its own: that tells which packets of the joined file are its."""
    ext = name.split(".")[1]
    encoder = ["-c:v", "libx264", "-g", "24", "-bf", "3"] if ext == "ts" else ["-c:v", "mpeg2video", "-g", "15",
                                                                             "-bf", "2", "-q:v", "4"]
    path, data, parts = str(tmp_path / name), b"", []
    for n, (seconds, offset, start, length) in enumerate(PATCHY[name]):
        one = str(tmp_path / f"part.{ext}")
        sound = ["-itsoffset", str(start), "-f", "lavfi", "-i",
                 f"sine=f={400 + 100 * n}:sample_rate=48000:duration={length}"] if length else []
        _ffmpeg("-f", "lavfi", "-i", f"testsrc2=size=96x64:rate=30:duration={seconds}", *sound, "-map", "0:v",
                *(["-map", "1:a", "-c:a", "mp2" if ext != "vob" else "ac3", "-b:a", "128k"] if sound else []), *encoder,
                "-pix_fmt", "yuv420p", "-output_ts_offset", str(offset), one)
        parts.append(joins.listing(one))
        with open(one, "rb") as f:
            data += f.read()
    with open(path, "wb") as f:
        f.write(data)
    plan = joins.analyse(path)
    assert plan.parts == len(parts) and not plan.unsure

    def shift(stream, k):
        return [x for first, x in plan.runs[stream] if first <= k][-1]
    seen = {"video": 0, "audio": 0}
    streams = {"video": plan.video, "audio": plan.sound[0]}
    end = 0.0
    for n, part in enumerate(parts):
        pictures = [r for r in part if r.kind == "video"]
        moved = shift(plan.video, seen["video"] + len(pictures) // 2)
        for kind in seen:
            mine = [r for r in part if r.kind == kind]
            wrong = [k for k in range(len(mine)) if abs(shift(streams[kind], seen[kind] + k) - moved) > 1e-4]
            assert len(wrong) <= (kind == "audio"), (n, kind, wrong)     # (a packet cut in two by the join)
            seen[kind] += len(mine)
        # and the part goes on where the one before ended, with no hole worth mentioning
        times = plan.times[plan.video][seen["video"] - len(pictures):seen["video"]]
        assert -0.05 < min(times) - end < 0.6, (n, min(times), end)
        end = max(times)
    out = tmp_path / "copy.mkv"
    make_copy(path, out)
    assert hashes(str(out)) == hashes(path)


def copy_rows(plan, rows, shift=None, squeeze=None):
    """The listing a right copy of `rows` would have, with a track shifted or squeezed on request."""
    numbers, made = {}, []
    for r in rows:
        n = numbers[r.stream] = numbers.get(r.stream, -1) + 1
        t = plan.times[r.stream][n] + (shift or {}).get(r.stream, 0)
        if r.stream == 1 and squeeze is not None:
            t = min(t, squeeze)
        made.append(r._replace(pts=t, dts=None))
    return made


def test_the_copy_is_checked_against_the_original():
    rows = packets([(0, 4), (0, 4)], [(0, 4), (0, 4)])
    plan = joins.plan(rows)
    plan.tracks = {1: joins.Track(1, "ac3")}
    good = copy_rows(plan, rows)
    assert joins.compare(plan, good) == ""
    assert joins.compare(plan, copy_rows(plan, rows, {0: 0.07, 1: 0.07})) == ""     # (all of it starts later: fine)
    last = {s: max(k for k, r in enumerate(good) if r.stream == s) for s in (0, 1)}
    assert "pictures" in joins.compare(plan, [r for k, r in enumerate(good) if k != last[0]])
    assert "packets" in joins.compare(plan, [r for k, r in enumerate(good) if k != last[1]])
    assert "sound tracks" in joins.compare(plan, good + [r._replace(stream=2) for r in good if r.stream == 1])
    assert "sound tracks" in joins.compare(plan, [r for r in good if r.stream == 0])
    # a picture at a wrong time; only the first few of a part may be a little off
    one = [k for k, r in enumerate(good) if r.stream == 0]
    for number, off, right in ((60, 0.05, False), (3, 0.1, True), (103, 0.1, True), (3, 0.3, False)):
        moved = list(good)
        moved[one[number]] = moved[one[number]]._replace(pts=moved[one[number]].pts + off)
        assert (joins.compare(plan, moved) == "") is right, (number, off)
    # as many packets is not enough: ffmpeg once squeezed the sound of two parts into one moment
    assert "wrong time" in joins.compare(plan, copy_rows(plan, rows, {1: 0.3}))
    assert "wrong time" in joins.compare(plan, copy_rows(plan, rows, squeeze=4.0))
    # a converted track has other packets: there must be sound wherever the original has some
    plan.tracks = {1: joins.Track(1, "pcm_dvd", "s16", 16)}
    other = [r for k, r in enumerate(good) if r.stream == 0] + [
        joins.Packet("audio", 1, k * 0.01, None, 0.01) for k in range(800)]
    assert joins.compare(plan, other) == ""
    assert "missing" in joins.compare(plan, [r for r in other if r.stream == 0 or not 3 < r.pts < 3.5])
    assert "missing" in joins.compare(plan, [r for r in other if r.stream == 0 or r.pts < 7.5])
    late = [r for r in other if r.stream == 0] + sorted(      # (a second's sound played over another second's)
        [r for r in other if r.stream == 1] + [joins.Packet("audio", 1, 3 + k * 0.01, None, 0.01) for k in range(100)],
        key=lambda r: r.pts)
    assert joins.compare(plan, late) != ""
    # an AAC track may lack the fragments around a join, and only those
    plan.tracks = {1: joins.Track(1, "aac")}
    skipped = plan.fragments(1)
    assert 0 < len(skipped) <= 16           # (12 around the join, 4 at the end)
    numbers = iter(range(10 ** 6))
    assert joins.compare(plan, [r for r in good if r.stream == 0 or next(numbers) not in skipped]) == ""
    numbers = iter(range(10 ** 6))
    assert joins.compare(plan, [r for r in good if r.stream == 0 or next(numbers) >= len(skipped)]) != ""


CUT = {     # (encoder, sound, what of the first and of the second recording is left, as shares of their bytes)
    "aac-end.ts": (OPEN_GOP, AAC, [(0, 0.67), (0, 1)]),                    # ffmpeg stops at a fragment of sound
    "aac-both.ts": (OPEN_GOP, AAC, [(0, 0.85), (0.3, 1)]),
    "aac-last.ts": (OPEN_GOP, AAC, [(0, 1), (0, 0.67)]),
    "middle.mpg": (MPEG2, MP2, [(0, 1), (0.2, 1)]),                        # starts amid pictures: made-up dts
    "late-pictures.ts": (MPEG2, MP2, [(0, 1), (0.5, 1)]),                  # old pictures held back behind new sound
}


@pytest.mark.parametrize("name", list(CUT))
def test_recordings_cut_off_at_either_end_can_be_copied(tmp_path, name):
    encoder, sound, shares = CUT[name]
    data = b""
    for n, (a, b) in enumerate(shares):
        part = make_part(str(tmp_path), n, encoder, name.split(".")[1], sound)
        unit = 188 if name.endswith(".ts") else 1
        data += part[int(len(part) * a) // unit * unit:int(len(part) * b) // unit * unit]
    path = str(tmp_path / name)
    with open(path, "wb") as f:
        f.write(data)
    plan = joins.analyse(path)
    assert plan.parts == 2 and not plan.unsure
    make_copy(path, tmp_path / "c.mkv")
    rows = joins.listing(path)
    assert len([r for r in joins.listing(str(tmp_path / "c.mkv")) if r.kind == "video"]) == len(
        [r for r in rows if r.kind == "video"])


def test_a_recording_whose_sample_rate_changes_is_not_offered(tmp_path):
    """(Matroska keeps one rate per AAC track: the second part would play at a wrong pitch.)"""
    data = b""
    for n, rate in enumerate((48000, 44100)):
        out = str(tmp_path / "part.ts")
        _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=96x64:rate=30:duration=3", "-f", "lavfi", "-i",
                f"sine=f=500:sample_rate={rate}:duration=3", *OPEN_GOP, "-pix_fmt", "yuv420p", "-c:a", "aac", out)
        with open(out, "rb") as f:
            data += f.read()
    path = str(tmp_path / "rates.ts")
    with open(path, "wb") as f:
        f.write(data)
    assert joins.analyse(path).unsure


def test_a_clock_that_rolls_over_in_a_joined_file_is_not_guessed_at(tmp_path):
    data = b"".join(make_part(str(tmp_path), n, MPEG2, "ts", MP2, 8 if n else 4, 95439 if n else 0) for n in (0, 1))
    path = str(tmp_path / "x.ts")
    with open(path, "wb") as f:
        f.write(data)
    assert joins.analyse(path).unsure


def test_a_copy_that_reorders_pictures_in_a_clock_that_has_no_dts_for_its_first_packets_is_one_part(sample,
                                                                                                  tmp_path):
    """Matroska stores no dts, and ffprobe has none for the first packets of the copy. Taking their pts
    where the later packets give a dts reads as a step back (the pictures are reordered): a good copy
    was judged to still jump."""
    src = sample("open.ts")
    out = tmp_path / "copy.mkv"
    make_copy(src.path, out)
    rows = joins.listing(str(out))
    assert any(r.kind == "video" and r.dts is None for r in rows) and any(r.dts is not None for r in rows)
    assert joins.plan(rows).parts == 1


def test_finish_gives_the_copy_a_free_name_and_never_replaces_a_file(sample, tmp_path):
    src = sample("back.ts")
    plan = joins.analyse(src.path)
    partial, final = str(tmp_path / "c.partial.mkv"), str(tmp_path / "c.mkv")
    subprocess.run(joins.command(src.path, partial, plan), capture_output=True, check=True)
    (tmp_path / "c.mkv").write_bytes(b"mine")        # (appeared while the copy was being checked)
    problem, name = joins.finish(plan, partial, final)
    assert problem == "" and name == str(tmp_path / "c_1.mkv") and not os.path.exists(partial)
    assert (tmp_path / "c.mkv").read_bytes() == b"mine"
    # a copy that is not right keeps its partial name (the app deletes it)
    broken = str(tmp_path / "b.partial.mkv")
    shutil.copy(name, broken)
    plan.counts[plan.video] += 1
    problem, name = joins.finish(plan, broken, str(tmp_path / "b.mkv"))
    assert "pictures" in problem and name == "" and os.path.exists(broken) and not (tmp_path / "b.mkv").exists()


def test_a_file_with_too_many_joins_is_left_alone():
    runs = {0: [(i * 10, float(i)) for i in range(2000)], 1: [(i * 10, float(i)) for i in range(2000)]}
    cmd = joins.command("in.ts", "out.mkv", joins.Plan(runs, 1.0, 0, [1], tracks={}))
    assert joins.too_long(cmd) and not joins.too_long(["ffmpeg", "-i", "in.ts", "out.mkv"])


# ------------------------------------------------------------------ clips cut from the copy
@pytest.mark.parametrize("name", ["back.mpg", "ahead.ts", "open.ts", "three.ts"])
def test_clips_over_the_join_are_complete(sample, tmp_path, name):
    src = sample(name)
    out = tmp_path / "copy.mkv"
    make_copy(src.path, out)
    info = probe(str(out))
    pics = frames(str(out))
    t = [x for x, _ in pics]
    for k in (95, 110, 119, 120, 121, 135, FRAMES * 2 - 10):
        if k + 30 >= len(t):
            continue
        for audio in ("copy", "none"):
            clip = tmp_path / "clip.mkv"
            cmd = build_command(info, t[k], t[k + 30], str(clip), ExportSettings(mode="nvenc", fps=None, audio=audio))
            run(cpu_encoder(cmd, clip))
            assert hashes(str(clip)) == [h for _, h in pics[k:k + 30]], (name, k, audio)
    # and the lossless cut between two keyframes on each side of the join
    below = [x for x in info.keyframes if x < t[FRAMES] - 0.2]
    above = [x for x in info.keyframes if x > t[FRAMES] + 0.2]
    a, b = below[-2], above[1]
    clip = tmp_path / "lossless.mkv"
    run(build_command(info, a, b, str(clip), ExportSettings(mode="lossless")))
    want = [h for x, h in pics if a - 0.001 <= x < b - 0.001]
    got = hashes(str(clip))
    assert [h for h in got if h in set(want)] == want and len(got) - len(want) <= 1


def test_the_copy_job_reports_its_progress(sample, tmp_path):
    src = sample("back.ts")
    plan = joins.analyse(src.path)
    job = ExportJob(joins.command(src.path, str(tmp_path / "c.mkv"), plan), plan.duration)
    seen = []
    job.progress.connect(seen.append)
    got = _run_job(job, timeout=60)
    assert got and got[0][0] is True, got
    assert seen and all(0.0 <= x <= 1.0 for x in seen) and seen[-1] == 1.0


# ------------------------------------------------------------------ the window
@pytest.fixture
def window(monkeypatch):
    """A main window that asks quickly; boxes that would block are recorded instead of shown."""
    w = appmod.MainWindow()
    w._join_ask.setInterval(10)
    w.shown = []
    for kind in ("critical", "warning", "information"):
        monkeypatch.setattr(appmod.QMessageBox, kind, staticmethod(lambda parent, title, text, *a, _k=kind: w.shown.append((_k, title, text))))
    yield w
    w.close()
    w.deleteLater()
    APP.processEvents()


class FakeJob:
    """Stands for an export that is running (the window only asks whether there is one, and may cancel it)."""

    def cancel(self):
        pass

    def wait(self, *args):
        return True


def wait(cond, timeout=30):
    end = time.time() + timeout
    while not cond() and time.time() < end:
        APP.processEvents()
        time.sleep(0.01)
    return cond()


def settle(w, seconds=0.5):
    """Let the window do what it is going to do (the keyframe scan, the reading of the joins)."""
    end = time.time() + seconds
    while time.time() < end or any(t.isRunning() for t in w._probe_threads + w._join_threads):
        APP.processEvents()
        time.sleep(0.01)


def open_and_wait(w, path):
    w.open_file(path)
    assert wait(lambda: w.info is not None and w.info.path == path and w.info.keyframes)


def offer(w):
    assert wait(lambda: w._join_box is not None), "no offer"
    return w._join_box


def button(box, text):
    return next(b for b in box.buttons() if b.text() == text)


@pytest.fixture
def work(sample, tmp_path):
    """A folder with a copy of the joined file (so that the fixed copy lands there)."""
    def get(name="back.ts"):
        path = str(tmp_path / name)
        shutil.copy(sample(name).path, path)
        return path
    return get


def only(folder, *names):
    assert sorted(os.listdir(folder)) == sorted(names), os.listdir(folder)


def test_the_offer_appears_and_can_be_declined(window, work, tmp_path):
    path = work()
    w = window
    open_and_wait(w, path)
    box = offer(w)
    text = box.text()
    assert "2 recordings joined together" in text and "time jumps" in text and "clips can lose frames" in text
    assert '"back (fixed).mkv"' in text and "no quality" in text and "original is not changed" in text
    assert "picture track" not in text and box.isModal()      # (open(): the window waits, the program does not)
    assert [b.text() for b in box.buttons()] == ["Make fixed copy", "Keep original"]
    assert box.defaultButton().text() == "Make fixed copy" and box.icon() == appmod.QMessageBox.Question
    assert w.a_fixed.isEnabled()
    button(box, "Keep original").click()          # (the window goes on: nothing here blocks)
    assert w._join_box is None and w._copy is None
    only(tmp_path, "back.ts")
    # not asked again for this file in this session
    w.open_file(path)
    settle(w, 0.4)
    assert w._join_box is None and w.a_fixed.isEnabled()
    # ... until the menu asks for it
    w.a_fixed.trigger()
    offer(w)
    button(w._join_box, "Keep original").click()
    only(tmp_path, "back.ts")


def test_accepting_makes_the_copy_and_opens_it(window, work, tmp_path):
    path = work("open.ts")
    before = md5(path)
    w = window
    open_and_wait(w, path)
    w.last_export = None
    button(offer(w), "Make fixed copy").click()
    assert w._copy is not None and w._exporting() and w.qx_cancel.isVisibleTo(w)
    assert wait(lambda: w._copy is None and w.info.path.endswith("(fixed).mkv"))
    only(tmp_path, "open.ts", "open (fixed).mkv")
    assert md5(path) == before
    assert hashes(w.info.path) == hashes(path) and w.last_export is None
    assert wait(lambda: w.info.keyframes) and not w.info.clock_jumps and not w.a_fixed.isEnabled()
    settle(w, 0.3)
    assert w._join_box is None and not w.shown


def test_the_menu_makes_a_copy_after_keep_original(window, work, tmp_path):
    w = window
    open_and_wait(w, work())
    button(offer(w), "Keep original").click()
    w.a_fixed.trigger()
    button(offer(w), "Make fixed copy").click()
    assert wait(lambda: w._copy is None and w.info.path.endswith("(fixed).mkv"))


def test_cancel_leaves_no_partial_file(window, work, tmp_path, monkeypatch):
    path = work()
    w = window
    open_and_wait(w, path)
    button(offer(w), "Make fixed copy").click()
    w.qx_cancel.click()                           # (ffmpeg is still starting)
    assert wait(lambda: w._copy is None)
    only(tmp_path, "back.ts")
    assert w.info.path == path and not w.qx_label.isVisibleTo(w) and "cancelled" in w.status.currentMessage()
    assert w.b_quick.isEnabled() and not w._exporting()
    # also while the finished copy is being checked
    def slow(plan, partial, final, on_start=None, cancelled=None):
        while not cancelled():
            time.sleep(0.01)
        return "", ""
    monkeypatch.setattr(appmod.joins, "finish", slow)
    w.a_fixed.trigger()
    button(offer(w), "Make fixed copy").click()
    assert wait(lambda: w._copy is not None and w._copy.checker is not None)
    assert w.qx_label.text() == "Checking the fixed copy"
    w.qx_cancel.click()
    assert wait(lambda: w._copy is None)
    only(tmp_path, "back.ts")
    assert w.info.path == path


@pytest.mark.parametrize("phase", ["copying", "checking"])
def test_closing_the_window_leaves_no_partial_file(window, work, tmp_path, monkeypatch, phase):
    path = work()
    w = window
    open_and_wait(w, path)
    if phase == "checking":
        def slow(plan, partial, final, on_start=None, cancelled=None):
            while not cancelled():
                time.sleep(0.01)
            return "", ""
        monkeypatch.setattr(appmod.joins, "finish", slow)
    button(offer(w), "Make fixed copy").click()
    if phase == "checking":
        assert wait(lambda: w._copy is not None and w._copy.checker is not None)
    monkeypatch.setattr(appmod.QMessageBox, "question", staticmethod(lambda *a, **k: appmod.QMessageBox.Yes))  # "Quit and stop?"
    w.close()
    assert w._copy is None
    only(tmp_path, "back.ts")


def test_an_existing_copy_is_offered_and_nothing_is_written(window, work, tmp_path):
    path = work()
    made = str(tmp_path / "back (fixed).mkv")
    make_copy(path, made)
    assert os.path.getmtime(made) >= os.path.getmtime(path)
    w = window
    open_and_wait(w, path)
    box = offer(w)
    assert "already saved" in box.text() and '"back (fixed).mkv"' in box.text()
    assert [b.text() for b in box.buttons()] == ["Open fixed copy", "Keep original"]
    button(box, "Open fixed copy").click()
    assert wait(lambda: w.info.path == made and w.info.keyframes)
    only(tmp_path, "back.ts", "back (fixed).mkv")
    assert w._copy is None


def test_a_copy_older_than_the_original_is_not_replaced(window, work, tmp_path):
    path = work()
    old = tmp_path / "back (fixed).mkv"
    old.write_bytes(b"an older file")
    os.utime(old, (1_000_000_000, 1_000_000_000))
    w = window
    open_and_wait(w, path)
    box = offer(w)
    assert '"back (fixed)_1.mkv"' in box.text() and "already saved" not in box.text()
    button(box, "Make fixed copy").click()
    assert wait(lambda: w._copy is None and w.info.path.endswith("(fixed)_1.mkv"))
    assert old.read_bytes() == b"an older file"
    only(tmp_path, "back.ts", "back (fixed).mkv", "back (fixed)_1.mkv")


def test_a_video_opened_meanwhile_is_not_replaced(window, work, tmp_path):
    path = work()
    other = str(tmp_path / "other.mp4")
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=160x96:rate=30:duration=2", "-c:v", "libx264", "-pix_fmt", "yuv420p", other)
    w = window
    said = []
    real = w.status.showMessage
    w.status.showMessage = lambda text, *a: (said.append(text), real(text, *a))[1]
    open_and_wait(w, path)
    button(offer(w), "Make fixed copy").click()
    w.open_file(other)
    assert wait(lambda: w._copy is None)
    assert wait(lambda: w.info is not None and w.info.path == other and w.info.keyframes)
    settle(w, 0.3)
    assert w.info.path == other and os.path.exists(tmp_path / "back (fixed).mkv")
    assert any(m.startswith("Saved the fixed copy: ") and m.endswith("back (fixed).mkv") for m in said), said


def test_the_copy_blocks_the_other_exports_and_they_block_it(window, work, tmp_path):
    w = window
    open_and_wait(w, work())
    button(offer(w), "Make fixed copy").click()
    assert w._copy is not None
    w.mark_in, w.mark_out = w.info.start_time, w.info.start_time + 1
    for call in (w.quick_export, w.export_clip, w.export_list, w.save_all_frames):
        w.status.clearMessage()
        call()
        assert w.status.currentMessage() in (appmod.JOIN_BUSY, "Wait for the export that is running to finish."), call
        assert w.quick_job is None and w.frames_run is None and not w.batch.running
    assert w._frames_blocked("x") and not w.b_quick.isEnabled()
    assert wait(lambda: w._copy is None)
    # the other way round: an export that runs keeps the copy from starting
    w.a_fixed.trigger()
    box = offer(w)
    w.quick_job = FakeJob()
    w._start_fixed_copy(w.info.path, w._join_plan, str(tmp_path / "x.mkv"))
    assert w._copy is None and "Wait for the export" in w.status.currentMessage()
    w.quick_job = None
    box.close()


def test_the_offer_waits_until_nothing_is_in_the_way(window, work):
    w = window
    w.quick_job = FakeJob()                     # an export runs
    open_and_wait(w, work())
    assert wait(lambda: w._join_pending)        # (the worker has read the file)
    settle(w, 0.3)
    assert w._join_box is None
    w.play_timer.setInterval(1000)
    w.play_timer.start()                       # the video plays (opening a file stops that: it starts now)
    w.quick_job = None
    settle(w, 0.4)
    assert w._join_box is None and w._join_pending
    w.play_timer.stop()
    dlg = appmod.QDialog(w)                    # a window that is modal
    dlg.open()
    settle(w, 0.4)
    assert w._join_box is None and w._join_pending
    dlg.close()
    dlg.deleteLater()
    offer(w)
    assert not w._join_pending


def test_the_offer_is_dropped_when_another_video_is_open_by_then(window, work, tmp_path):
    other = str(tmp_path / "other.mp4")
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=160x96:rate=30:duration=2", "-c:v", "libx264", "-pix_fmt", "yuv420p", other)
    w = window
    w.quick_job = FakeJob()
    open_and_wait(w, work())
    assert wait(lambda: w._join_pending)
    settle(w, 0.2)
    assert w._join_box is None
    w.open_file(other)
    assert wait(lambda: w.info is not None and w.info.path == other and w.info.keyframes)
    w.quick_job = None
    settle(w, 0.4)
    assert w._join_box is None and not w._join_pending and not w.a_fixed.isEnabled()
    # and an offer already on screen goes with the video
    w.close_video()
    w.quick_job = None


def test_a_video_that_is_closed_takes_its_offer_with_it(window, work):
    w = window
    open_and_wait(w, work())
    offer(w)
    w.close_video()
    assert w._join_box is None
    assert w._join_key(work()) not in w._join_declined


@pytest.mark.parametrize("name", ["gap5.ts", "wrap.ts", "wrap.mpg"])
def test_a_file_without_a_jump_gets_no_offer(window, sample, name):
    w = window
    open_and_wait(w, sample(name).path)
    settle(w, 0.6)
    assert w._join_box is None and not w._join_pending and not w.a_fixed.isEnabled() and w._copy is None


def test_a_file_whose_clock_jumps_but_that_is_one_recording_gets_no_offer(window, gap):
    w = window
    open_and_wait(w, gap["ts"])               # (the real plan: a picture gap with sound through it)
    settle(w, 0.6)
    assert w._join_box is None and w._join_plan is not None
    w.a_fixed.trigger()                       # the menu says so
    assert wait(lambda: "Nothing to fix" in w.status.currentMessage())


def test_a_file_with_too_many_joins_gets_no_offer_without_a_word(window, sample, monkeypatch):
    w = window
    monkeypatch.setattr(joins, "MAX_COMMAND_CHARS", 100)
    open_and_wait(w, sample("back.ts").path)
    settle(w, 0.6)
    assert w._join_box is None and not w.shown


def test_the_offer_says_what_is_left_out_and_how_much_room_is_free(window, work, monkeypatch):
    w = window
    open_and_wait(w, work("two-pictures.ts"))
    box = offer(w)
    assert "Only the first picture track and the sound tracks are kept in the copy." in box.text()
    assert box.icon() == appmod.QMessageBox.Question and "is free on that drive" not in box.text()
    w.close_video()
    usage = type("Usage", (), {"free": 10 * 1024})()
    monkeypatch.setattr(appmod.shutil, "disk_usage", lambda p: usage)
    w._join_declined.clear()
    open_and_wait(w, work("back.ts"))
    box = offer(w)
    assert box.icon() == appmod.QMessageBox.Warning and "Only 10.0 KB is free on that drive." in box.text()
    assert "picture track" not in box.text()


def test_a_folder_that_cannot_be_written_asks_for_another_place(window, work, tmp_path, monkeypatch):
    path = work()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    asked = []
    monkeypatch.setattr(appmod.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (asked.append(a[2]) or str(elsewhere / "mine"), "")))
    real = appmod.MainWindow._make_partial
    monkeypatch.setattr(appmod.MainWindow, "_make_partial",
                        staticmethod(lambda out: None if os.path.dirname(out) == str(tmp_path) else real(out)))
    w = window
    open_and_wait(w, path)
    button(offer(w), "Make fixed copy").click()
    assert wait(lambda: w._copy is None and w.info.path.endswith(".mkv"))
    assert asked and w.info.path == str(elsewhere / "mine.mkv")
    only(tmp_path, "back.ts", "elsewhere")
    # leaving the dialog makes nothing
    monkeypatch.setattr(appmod.QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: ("", "")))
    w._join_declined.clear()
    open_and_wait(w, path)
    button(offer(w), "Make fixed copy").click()
    assert w._copy is None
    only(tmp_path, "back.ts", "elsewhere")


def test_ffmpeg_failing_keeps_the_original_open(window, work, tmp_path, monkeypatch):
    """(An H.264 stream in .mpg has no times: ffmpeg may refuse it, and that is a normal result.)"""
    path = work()
    w = window
    open_and_wait(w, path)
    monkeypatch.setattr(appmod.joins, "command",
                        lambda src, out, plan: ["ffmpeg", "-v", "error", "-i", str(tmp_path / "missing.ts"), out])
    button(offer(w), "Make fixed copy").click()
    assert wait(lambda: w._copy is None)
    kind, title, text = w.shown[-1]
    assert kind == "critical" and "could not be made" in text and "original is unchanged" in text
    assert "Command:" in text and "Log:" in text and "missing.ts" in text
    only(tmp_path, "back.ts")
    assert w.info.path == path and w.b_play.isEnabled() and w.b_quick.isEnabled()


def test_a_copy_that_fails_the_check_is_deleted(window, work, tmp_path, monkeypatch):
    path = work()
    w = window
    open_and_wait(w, path)
    monkeypatch.setattr(appmod.joins, "finish", lambda plan, partial, final, *a: ("the copy has a different "
                                                                                  "number of pictures", ""))
    button(offer(w), "Make fixed copy").click()
    assert wait(lambda: w._copy is None)
    kind, title, text = w.shown[-1]
    assert kind == "critical" and "could not be made" in text and "original is unchanged" in text and "pictures" in text
    only(tmp_path, "back.ts")
    assert w.info.path == path


def test_the_check_runs_off_the_ui_thread(window, work, monkeypatch):
    import threading
    where = []
    real = appmod.joins.finish

    def spy(*a, **k):
        where.append(threading.current_thread() is threading.main_thread())
        return real(*a, **k)
    monkeypatch.setattr(appmod.joins, "finish", spy)
    w = window
    open_and_wait(w, work())
    button(offer(w), "Make fixed copy").click()
    assert wait(lambda: w._copy is None)
    assert where == [False]


# ------------------------------------------------------------------ what the plan will not guess at
def packets(pictures, sound, step=0.04, rate=0.024):
    """A listing made up from times: `pictures` and `sound` are lists of [start, seconds] pieces of one
    track each, packets of `step` and `rate` seconds, written in the order of the pieces (a piece that
    starts at an earlier time than the one before it is a step back of that track's clock) and side by
    side in the file as their time in the track."""
    rows = []
    for stream, pieces, every, kind in ((0, pictures, step, "video"), (1, sound, rate, "audio")):
        elapsed = 0.0
        for start, seconds, *where in pieces:
            elapsed = where[0] if where else elapsed
            for k in range(int(seconds / every)):
                t = start + k * every
                rows.append((elapsed + k * every, stream, joins.Packet(kind, stream, t, t, every)))
            elapsed += seconds
    return [r for _, _, r in sorted(rows, key=lambda x: x[:2])]


def test_sound_whose_own_clock_steps_back_inside_a_part_is_not_guessed_at():
    rows = packets([(0, 6)], [(0, 2), (1, 3)])             # (sound back to 1 s after 2 s, picture goes on)
    plan = joins.plan(rows)
    assert plan.unsure
    rows = packets([(0, 6)], [(0, 2), (20, 3)])            # (sound 20 s ahead, far from the picture)
    assert joins.plan(rows).unsure
    # a sound track that lands where the picture is after a long silence is fine
    assert not joins.plan(packets([(0, 20)], [(0, 2), (15, 3, 15)])).unsure
    assert not joins.plan(packets([(0, 6)], [(0, 6)])).unsure


def test_first_sound_that_comes_before_the_last_old_pictures_belongs_to_the_new_part():
    """The first recording has no sound and both clocks start at 0."""
    old, new = packets([(0, 4)], []), packets([(0, 4)], [(0, 4)])
    early = [r for r in new if r.stream == 1][:20]
    rows = old[:-4] + early + old[-4:] + [r for r in new if r not in early]
    plan = joins.plan(rows)
    assert plan.parts == 2 and not plan.unsure
    assert abs(plan.times[1][0] - 4.0) < 0.1, plan.times[1][0]


def test_sound_that_comes_back_just_before_a_join_stays_with_the_old_part():
    rows = packets([(0, 20)], [(0, 1), (19.5, 0.5, 19.5)]) + packets([(0, 20)], [])
    plan = joins.plan(rows)
    assert plan.parts == 2
    assert len(plan.runs[1]) == 1 and max(plan.times[1]) < 20.1


def test_sound_of_another_recording_does_not_hide_a_join():
    """(The third recording's clock runs through the hole between the first two.)"""
    rows = [r for start, seconds in ((0, 5), (30, 5), (0, 40)) for r in packets([(start, seconds)], [(start, seconds)])]
    plan = joins.plan(rows)
    assert plan.parts == 3 and not plan.unsure and abs(plan.duration - 50) < 0.5


def test_the_sample_rate_of_a_short_part_counts():
    times = [k * 1024 / 48000 for k in range(200)] + [5 + k * 1024 / 24000 for k in range(35)]
    paces = joins._paces([(0, 0.0), (200, 0.0)], times)
    assert len(paces) == 2 and max(paces) > 1.9 * min(paces)


def test_an_earlier_copy_that_was_deleted_or_replaced_is_forgotten(tmp_path):
    name = tmp_path / "x (fixed).mkv"
    for change in (lambda: name.unlink(), lambda: name.write_bytes(b"something else")):
        name.write_bytes(b"copy")
        plan = joins.plan(packets([(0, 4)], []))
        joins.note_copy(plan, str(name))
        joins.check_copy(plan)
        assert plan.existing == str(name)
        change()
        joins.check_copy(plan)
        assert plan.existing is None


def test_the_menu_says_when_a_file_cannot_be_fixed_safely_and_makes_no_offer(window, work, monkeypatch):
    real = joins.analyse

    def analyse(*args, **kwargs):
        plan = real(*args, **kwargs)
        plan.unsure = True
        return plan
    monkeypatch.setattr(appmod.joins, "analyse", analyse)
    w = window
    open_and_wait(w, work())
    settle(w, 0.6)
    assert w._join_box is None and not w._join_pending
    w.a_fixed.trigger()
    assert wait(lambda: "can't be fixed safely" in w.status.currentMessage())
    assert w._join_box is None


def test_the_offer_says_what_a_pause_would_cost_only_where_a_jump_goes_ahead(sample):
    assert not joins.analyse(sample("back.ts").path).pauses
    assert joins.analyse(sample("ahead.ts").path).pauses


def test_the_offer_tells_about_pauses(window, work, tmp_path):
    w = window
    open_and_wait(w, work("ahead.ts"))
    assert "If it is one recording with long pauses, the copy leaves the pauses out." in offer(w).text()
    w.close_video()
    w._join_declined.clear()
    open_and_wait(w, work("back.ts"))
    assert "pauses" not in offer(w).text()


# ------------------------------------------------------------------ many joins
def test_a_file_of_many_joins_is_copied_in_one_go(tmp_path):
    """The setts expressions are balanced trees: a chain with one if per join (nested a hundred deep) is
    refused by ffmpeg."""
    part = make_part(str(tmp_path), 0, MPEG2, "ts", MP2, 0.4)
    path = str(tmp_path / "many.ts")
    with open(path, "wb") as f:
        f.write(part * 200)
    plan = joins.analyse(path)
    assert plan.parts == 200 and not plan.unsure
    cmd = joins.command(path, str(tmp_path / "many.mkv"), plan)
    assert not joins.too_long(cmd)
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-600:]
    assert joins.compare(plan, joins.listing(str(tmp_path / "many.mkv"))) == ""
    times = [t for t, _ in frames(str(tmp_path / "many.mkv"))]
    assert len(times) == 200 * 12 and min(b - a for a, b in zip(times, times[1:])) > 0


def test_the_deepest_expression_is_logarithmic_and_ffmpeg_takes_a_plan_near_the_limit(tmp_path):
    runs = [(i * 7, round(0.5 * i, 6)) for i in range(2000)]
    text = joins.setts(runs)
    level = deepest = 0
    for ch in text:
        level += ch == "("
        deepest = max(deepest, level)
        level -= ch == ")"
    assert deepest <= 16 + 4, deepest                                       # 2000 parts: about 11 ifs deep
    # a made-up plan as long as the app lets a command be, run by the real ffmpeg on a small file
    src = str(tmp_path / "one.ts")
    with open(src, "wb") as f:
        f.write(make_part(str(tmp_path), 0, MPEG2, "ts", MP2, 1))
    base = joins.analyse(src)
    n = 100
    streams = list(base.runs)
    while True:
        base.runs = {s: [(i * 3, round(0.37 * i, 3)) for i in range(n + 1)] for s in streams}
        if joins.too_long(joins.command(src, str(tmp_path / "x.mkv"), base)):
            break
        n += 1
    base.runs = {s: [(i * 3, round(0.37 * i, 3)) for i in range(n)] for s in streams}
    cmd = joins.command(src, str(tmp_path / "x.mkv"), base)
    assert not joins.too_long(cmd) and len(joins.command_text(cmd)) > joins.MAX_COMMAND_CHARS - 300
    assert n > 150, n
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-600:]


# ------------------------------------------------------------------ cancelling does not wait for Python
def test_planning_and_reading_ask_for_a_cancel_every_few_thousand_packets(monkeypatch):
    rows = [joins.Packet("video", 0, i * 0.04, i * 0.04, 0.04) for i in range(100_000)]
    asked = []

    def cancelled():
        asked.append(1)
        return len(asked) >= 3
    with pytest.raises(joins.Cancelled):
        joins.plan(rows, cancelled)
    assert len(asked) == 3                                       # (0, 4096, 8192 packets)
    asked.clear()
    lines = "\n".join(f"video,0,{i * 0.04:.3f},{i * 0.04:.3f},0.04" for i in range(100_000))
    monkeypatch.setattr(joins, "_run", lambda args, on_start=None: lines)
    with pytest.raises(joins.Cancelled):
        joins.listing("x.ts", None, cancelled)
    assert len(asked) == 3


def test_finish_gives_up_when_cancelled_and_never_gives_the_copy_its_name(sample, tmp_path):
    src = sample("back.ts")
    plan = joins.analyse(src.path)
    partial, final = str(tmp_path / "c.partial.mkv"), str(tmp_path / "c.mkv")
    subprocess.run(joins.command(src.path, partial, plan), capture_output=True, check=True)
    with pytest.raises(joins.Cancelled):
        joins.finish(plan, partial, final, None, lambda: True)
    assert os.path.exists(partial) and not os.path.exists(final)
    # cancelled after the check, before the rename
    state = {"go": False}
    real = joins.compare
    try:
        joins.compare = lambda a, b, c=None: (state.update(go=True), real(a, b))[1]
        assert joins.finish(plan, partial, final, None, lambda: state["go"]) == ("", "")
    finally:
        joins.compare = real
    assert os.path.exists(partial) and not os.path.exists(final)


def test_a_cancelled_worker_ends_quickly_without_an_answer():
    def long_job(on_start, cancelled):
        while True:
            if cancelled():
                raise joins.Cancelled
            time.sleep(0.005)
    t = appmod.JoinThread(long_job, 1)
    got = []
    t.done.connect(lambda *a: got.append(a))
    t.failed.connect(lambda *a: got.append(a))
    t.start()
    time.sleep(0.1)
    t.cancel()
    began = time.time()
    assert t.wait(2000) and time.time() - began < 1
    APP.processEvents()
    assert got == []


# ------------------------------------------------------------------ the partial file and the copy's identity
def test_the_partial_file_is_made_exclusively_and_is_ours(tmp_path):
    out = str(tmp_path / "c (fixed).mkv")
    a = appmod.MainWindow._make_partial(out)
    b = appmod.MainWindow._make_partial(out)          # (a second window asking at the same moment)
    assert a != b and os.path.exists(a) and os.path.exists(b) and ".partial" in a
    assert appmod.MainWindow._make_partial(str(tmp_path / "nowhere" / "c.mkv")) is None
    assert appmod.MainWindow._discard(a) and not os.path.exists(a)
    assert appmod.MainWindow._discard(a)              # (already gone)
    os.remove(b)


def test_ffmpeg_overwrites_the_file_that_was_made_for_it(sample, tmp_path):
    src = sample("back.ts")
    plan = joins.analyse(src.path)
    partial = appmod.MainWindow._make_partial(str(tmp_path / "c.mkv"))
    r = subprocess.run(joins.command(src.path, partial, plan), capture_output=True, text=True)
    assert r.returncode == 0 and os.path.getsize(partial) > 1000


def test_a_file_that_cannot_be_deleted_is_named_in_the_status_bar(window, tmp_path, monkeypatch):
    w = window
    partial = tmp_path / "c.partial.mkv"
    partial.write_bytes(b"x")
    run = appmod.FixedCopy(str(tmp_path / "c.ts"), None, str(tmp_path / "c.mkv"), str(partial), 1)
    run.cancelled = True
    w._copy = run

    def refuse(path):
        raise PermissionError(path)
    monkeypatch.setattr(appmod.os, "remove", refuse)
    monkeypatch.setattr(appmod.time, "sleep", lambda s: None)
    w._copy_end(run, "Fixed copy cancelled.")
    assert str(partial) in w.status.currentMessage() and "could not be deleted" in w.status.currentMessage()
    assert w._copy is None


def test_the_copy_carries_a_fingerprint_but_not_the_name_of_its_original(sample, tmp_path):
    src = sample("back.ts")
    out = tmp_path / "copy.mkv"
    plan = make_copy(src.path, out)

    def tags(path):
        text = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
                              capture_output=True, text=True).stdout
        import json
        data = json.loads(text)
        found = {k.upper(): v for k, v in data["format"].get("tags", {}).items()}
        for s in data["streams"]:
            found.update({k.upper(): v for k, v in s.get("tags", {}).items() if k.upper().startswith("SIMPLECUT")})
        return found
    got = tags(out)
    assert got[joins.TAG] == plan.source == joins.fingerprint(src.path)
    assert not any("back" in str(v) for v in got.values())      # (clips cut from the copy inherit its tags)


def test_a_clip_cut_from_the_copy_does_not_count_as_the_copy(sample, tmp_path):
    ts = tmp_path / "holiday.ts"
    shutil.copy(sample("back.ts").path, ts)
    make_copy(str(ts), tmp_path / "whole.mkv")
    clip = tmp_path / "holiday (fixed)_2.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(tmp_path / "whole.mkv"), "-t", "2", "-c", "copy", str(clip)],
                   check=True)
    assert joins.analyse(str(ts)).existing is None
    os.replace(tmp_path / "whole.mkv", tmp_path / "holiday (fixed)_3.mkv")
    assert joins.analyse(str(ts)).existing == str(tmp_path / "holiday (fixed)_3.mkv")


def test_only_a_copy_of_this_very_file_that_is_not_older_counts_as_its_copy(sample, tmp_path):
    ts = tmp_path / "holiday.ts"
    shutil.copy(sample("back.ts").path, ts)
    mpg = tmp_path / "holiday.mpg"
    shutil.copy(sample("back.ts").path, mpg)             # (the same bytes under another name: a different file)
    make_copy(str(ts), tmp_path / "holiday (fixed).mkv")
    assert joins.analyse(str(ts)).existing == str(tmp_path / "holiday (fixed).mkv")
    assert joins.analyse(str(mpg)).existing is None      # (holiday (fixed).mkv is the .ts's)
    # the .mpg's own copy goes to the next name, and each finds its own
    make_copy(str(mpg), tmp_path / "holiday (fixed)_1.mkv")
    assert joins.analyse(str(mpg)).existing == str(tmp_path / "holiday (fixed)_1.mkv")
    assert joins.analyse(str(ts)).existing == str(tmp_path / "holiday (fixed).mkv")
    # a copy older than the file is passed over, and so is one that is still being written
    made = os.path.getmtime(tmp_path / "holiday (fixed).mkv")
    os.utime(ts, (made + 100, made + 100))
    assert joins.analyse(str(ts)).existing is None
    os.utime(ts, (made - 100, made - 100))
    assert joins.analyse(str(ts)).existing == str(tmp_path / "holiday (fixed).mkv")
    os.replace(tmp_path / "holiday (fixed).mkv", tmp_path / "holiday (fixed).partial.mkv")      # (being written)
    assert joins.analyse(str(ts)).existing is None
    os.replace(tmp_path / "holiday (fixed).partial.mkv", tmp_path / "holiday (fixed) final.mkv")  # (another name)
    assert joins.analyse(str(ts)).existing is None


def test_a_same_named_copy_of_another_file_is_not_offered_to_open(window, work, tmp_path):
    path = work("back.ts")
    other = str(tmp_path / "other.ts")
    shutil.copy(path, other)
    make_copy(other, tmp_path / "back (fixed).mkv")       # (its tag is other.ts's)
    w = window
    open_and_wait(w, path)
    box = offer(w)
    assert "already saved" not in box.text() and '"back (fixed)_1.mkv"' in box.text()
    box.close()


# ------------------------------------------------------------------ a failed open meanwhile
@pytest.fixture
def garbage(tmp_path):
    path = tmp_path / "garbage.ts"
    path.write_bytes(os.urandom(5000))
    return str(path)


def test_the_offer_still_comes_after_another_file_failed_to_open(window, work, garbage):
    w = window
    w.quick_job = FakeJob()
    open_and_wait(w, work())
    assert wait(lambda: w._join_pending)
    w.open_file(garbage)
    assert wait(lambda: any(kind == "critical" for kind, *_ in w.shown))
    assert not w._opening and w.info is not None and w.info.path.endswith("back.ts")
    w.quick_job = None
    assert offer(w)


def test_the_finished_copy_is_opened_after_another_file_failed_to_open(window, work, garbage):
    w = window
    open_and_wait(w, work())
    button(offer(w), "Make fixed copy").click()
    w.open_file(garbage)
    assert wait(lambda: w._copy is None)
    assert wait(lambda: w.info is not None and w.info.path.endswith("(fixed).mkv"))


# ------------------------------------------------------------------ the samples' sound, sample by sample
def decoded(path):
    import av
    import numpy as np
    with av.open(path) as c:
        parts = [f.to_ndarray().astype(np.int64).ravel() for f in c.decode(audio=0)]
    return np.concatenate(parts)


@pytest.mark.parametrize("name", ["pcm16.vob", "pcm24.vob", "bluray.m2ts", "pcm-cut.vob", "pcm-mute-middle.vob"])
def test_converted_sound_has_the_very_samples_of_the_original(sample, tmp_path, name):
    import numpy as np
    src = sample(name)
    out = tmp_path / "c.mkv"
    make_copy(src.path, out)
    before, after = decoded(src.path), decoded(str(out))
    assert len(before) == len(after) and np.array_equal(before, after), (len(before), len(after))


@pytest.mark.parametrize("name", ["pcm16.vob", "pcm24.vob", "bluray.m2ts"])
def test_converted_sound_stays_with_its_picture(sample, tmp_path, name):
    src = sample(name)
    out = tmp_path / "c.mkv"
    make_copy(src.path, out)
    lag = sound_lag(str(out), src.parts)
    assert max(lag) - min(lag) < 0.01 and max(abs(x) for x in lag) < 0.1, lag
