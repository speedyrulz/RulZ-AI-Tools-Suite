"""Clips with exactly the frame count a video model takes: the counts and rates (framegrid), what the clip list
and the settings keep of them, and real exports by both routes, plain and with distortion repair.

Run with:  python -m pytest tests   (from the app folder, inside its .venv).
CPU only: libx264 stands in for the NVENC encoder.
"""
import json
import os
import subprocess
from fractions import Fraction

import av
import pytest

from test_core import APP, _run_job  # noqa: F401  (sets up Qt, the settings file and sys.path)

from simplecut import cliplist, defaults, export, framegrid, probe as probemod  # noqa: E402
from simplecut.cliplist import (DONE, FAILED, BatchExport, ClipEntry, ClipList, ClipListPanel,  # noqa: E402
                                entry_settings)
from simplecut.export import (FRAMES_OFF_PREFIX, ExportJob, ExportSettings, build_command, build_commands,  # noqa: E402
                              build_frames_command, build_piped_commands, count_frames, exact_lossless_ok,
                              frames_off, frames_settings, make_export_job, make_frames_job)
from simplecut.framegrid import MODELS, frames_that_fit, model, same_rate, seconds, snap, snap_down, valid  # noqa: E402
from simplecut.probe import VideoInfo, have_ffmpeg, probe  # noqa: E402

needs_ffmpeg = pytest.mark.skipif(not have_ffmpeg(), reason="ffmpeg/ffprobe not on PATH")
MP4 = "mov,mp4,m4a,3gp,3g2,mj2"
SIZE = (160, 96)
SECONDS = 9
RATES = {"23.976": "24000/1001", "25": "25", "29.97": "30000/1001", "30": "30", "59.94": "60000/1001", "60": "60"}
COUNTS = [("16", 81), ("24", 121), ("24", 56)]       # (56: 17n+5)


@pytest.fixture(autouse=True)
def _runs_anywhere(monkeypatch):
    """The app is for Windows, and starts processes with a flag no other system takes."""
    if os.name != "nt":
        monkeypatch.setattr(probemod, "CREATE_NO_WINDOW", 0)
        try:
            from simplecut.repair import export as repair_export
        except ImportError:
            return
        monkeypatch.setattr(repair_export, "NO_WINDOW", 0)


@pytest.fixture
def ini(tmp_path, monkeypatch):
    monkeypatch.setenv(defaults.SETTINGS_ENV, str(tmp_path / "settings.ini"))
    return defaults.settings


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    """video(rate name, extension, more encoder options): a source of SECONDS with sound."""
    folder, made = tmp_path_factory.mktemp("exact"), {}

    def get(rate, ext, *codec, sound="aac", length=SECONDS):
        key = rate, ext, codec, sound, length
        if key not in made:
            path = str(folder / f"{len(made)}.{ext}")
            r = subprocess.run(
                ["ffmpeg", "-y", "-v", "error",
                 "-f", "lavfi", "-i", f"testsrc2=size=160x96:rate={RATES.get(rate, rate)}",
                 "-f", "lavfi", "-i", "sine=sample_rate=48000", "-t", str(length), *(codec or ("-c:v", "libx264")),
                 "-preset", "ultrafast", "-g", "24", "-pix_fmt", "yuv420p", "-c:a", sound, path],
                capture_output=True, text=True)
            assert r.returncode == 0, r.stderr[-500:]
            made[key] = probe(path)
        return made[key]
    return get


def nominal(start, n, fps):
    return start + seconds(n, fps)


def exact(fps, n, **kw):
    return ExportSettings(mode="nvenc", fps=fps, frames=n, **kw)


def value(cmd, option):
    return cmd[len(cmd) - 1 - cmd[::-1].index(option) + 1]


def on_cpu(cmd):
    """The command with NVENC swapped for libx264; everything else stays."""
    i = cmd.index("-c:v")
    return cmd[:i] + ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "20"] + cmd[cmd.index("-pix_fmt", i):]


def cpu_job(*args, **kw):
    """make_export_job's own job, decoding and encoding on the CPU."""
    job = make_export_job(*args, **kw)
    if isinstance(job, ExportJob):
        if "-c:v" in job.cmds[-1]:
            job.cmds = [on_cpu(job.cmds[-1])]
    else:
        dec, enc = job.attempts[-1]
        job.attempts = [(dec, on_cpu(enc))]
    return job


def repair_for(info):
    pytest.importorskip("cv2")
    from simplecut.repair.core.params import Corrections
    from simplecut.repair.export import RepairExport
    from simplecut.repair.pipeline import RepairSettings, RepairState
    c = Corrections()
    c.distortion.enabled, c.distortion.intensity = True, 60
    state = RepairState.build(RepairSettings(c, 0, False), info.width, info.height, info.rotation)
    return RepairExport(state, 0, False, info.rotation, (info.width, info.height))


def export_clip(info, start, n, fps, out, repair=False, **kw):
    """Run the real job for the clip; (frames in the file, the job)."""
    s = exact(fps, n, **kw)
    if repair:
        s.repair = repair_for(info)
    job = cpu_job(info, start, nominal(start, n, fps), str(out), s)
    got = _run_job(job, timeout=90)
    assert got and got[0][0], got
    return shown(str(out)), job


def shown(path):
    with av.open(path) as c:
        return sum(1 for _ in c.decode(video=0))


# ------------------------------------------------------------------ frame counts
def test_the_models():
    assert [m.label for m in MODELS] == ["Wan 2.2 14B", "Wan 2.2 5B / PAN 2", "LTX", "MiniMax H3", "Custom"]
    assert [m.fps for m in MODELS] == ["16", "24", "24", "24", ""]
    first = {m.key: [n for n in range(-20, 60) if valid(m, n)][:4] for m in MODELS}
    assert first == {"wan22_14b": [5, 9, 13, 17], "wan22_5b": [5, 9, 13, 17], "ltx": [9, 17, 25, 33],
                     "h3": [5, 22, 39, 56], "custom": [1, 2, 3, 4]}
    assert model("ltx").label == "LTX" and model("") is None and model("gone") is None


@pytest.mark.parametrize("m", MODELS, ids=lambda m: m.key)
def test_snapping_gives_the_nearest_valid_count(m):
    counts = [n for n in range(0, 400) if valid(m, n)]
    for n in range(-3, 300):
        near = min(counts, key=lambda c: (abs(c - n), -c))
        assert snap(m, n) == near, n
        assert snap_down(m, n) == max((c for c in counts if c <= n), default=None), n


def test_seconds_and_what_fits():
    assert seconds(81, "16") == 5.0625 and seconds(24000, "24000/1001") == 1001.0
    wan = model("wan22_14b")
    assert frames_that_fit(wan, "16", 5.0625) == 81 == frames_that_fit(wan, "16", 5.31)
    assert frames_that_fit(wan, "16", 5.062) == 81        # (Matroska: whole milliseconds)
    assert frames_that_fit(wan, "16", 5.06) == 77
    assert frames_that_fit(wan, "16", 0.3) is None and frames_that_fit(wan, "16", 0.0) is None
    for m in MODELS:
        for fps in ("16", "24", "24000/1001"):
            for n in (snap(m, 60), snap(m, 200)):
                assert frames_that_fit(m, fps, seconds(n, fps)) == n


def test_same_rate_allows_a_quarter_frame_of_drift():
    ntsc = 24000 / 1001
    assert same_rate(ntsc, "24000/1001", 10_000) and same_rate(24.0, "24", 10_000)
    assert same_rate(ntsc, "24", 121 / 24) and not same_rate(ntsc, "24", 11.0)
    assert not same_rate(25.0, "24", 1.0) and not same_rate(30.0, "16", 0.5)


# ------------------------------------------------------------------ the clip list
def test_an_entry_keeps_its_frame_count():
    e = ClipEntry(1.0, 1.0 + seconds(81, "16"), out_fps="16", out_frames=81)
    d = json.loads(json.dumps(e.to_dict()))
    back = ClipEntry.from_dict(d)
    assert (back.out_fps, back.out_frames) == ("16", 81) and back.same_clip(e)
    assert e.describe() == "81 frames at 16 fps" and e.tags() == "81f" and not e.needs_reencode
    turned = ClipEntry(0, 1, out_fps="24000/1001", out_frames=24, hflip=True)
    assert turned.describe().startswith("24 frames at 23.976 fps\n") and turned.tags() == "24f, turned"
    for other in (ClipEntry(e.start, e.end), ClipEntry(e.start, e.end, out_fps="24", out_frames=81),
                  ClipEntry(e.start, e.end, out_fps="16", out_frames=77)):
        assert not e.same_clip(other) and not other.same_clip(e)


def test_entries_built_by_position_mean_what_they_did():
    e = ClipEntry(0.0, 1.0, 90, True, (0, 0, 8, 8), (4, 4), None, "", None, None, FAILED, "o", "why", 0.5)
    assert (e.status, e.out_path, e.error, e.progress, e.out_fps, e.out_frames) == (FAILED, "o", "why", 0.5, None, None)


def test_a_stored_frame_count_is_checked():
    d = ClipEntry(0.0, 5.0, out_fps="16", out_frames=80).to_dict()
    assert ClipEntry.from_dict({**d, "out_fps": "24000 / 1001"}).out_fps == "24000/1001"
    for bad in ({"out_fps": None}, {"out_frames": None}, {"out_frames": 0}, {"out_frames": -5}, {"out_frames": True},
                {"out_frames": 81.0}, {"out_frames": "81"}, {"out_fps": 16}, {"out_fps": ""}, {"out_fps": "junk"},
                {"out_fps": "0"}, {"out_fps": "1/0"}, {"out_fps": "Same as source"}, {"out_fps": ["16"]}):
        with pytest.raises(ValueError):
            ClipEntry.from_dict({**d, **bad})
    one_gone = {k: v for k, v in d.items() if k != "out_fps"}
    with pytest.raises(ValueError):
        ClipEntry.from_dict(one_gone)


def test_a_list_from_before_loads_whole(ini, tmp_path):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x" * 100)
    lst = ClipList(str(video))
    lst.entries = [ClipEntry(0.0, 1.0), ClipEntry(1.0, 3.0, 90), ClipEntry(3.0, 5.0, out_fps="16", out_frames=32)]
    assert lst.save()
    path = cliplist.store_path(str(video))
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    assert [(e.out_fps, e.out_frames) for e in ClipList.load(str(video))] == [(None, None)] * 2 + [("16", 32)]
    for c in d["clips"]:
        del c["out_fps"], c["out_frames"]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f)
    old = ClipList.load(str(video))
    assert len(old) == 3 and not old.dropped and all(e.out_fps is e.out_frames is None for e in old)
    d["clips"][1]["out_frames"] = 5       # one unusable entry costs only itself
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f)
    assert (len(ClipList.load(str(video))), ClipList.load(str(video)).dropped) == (2, 1)


# ------------------------------------------------------------------ the settings
def test_the_frame_model_is_remembered(ini):
    assert defaults.load_frame_model() == ("", 81, "24")
    defaults.save_frame_model("h3", 56, "24000/1001")
    assert defaults.load_frame_model() == ("h3", 56, "24000/1001")
    defaults.save_ui_defaults(defaults.UiDefaults())
    defaults.save_frame_model("", 56, "12.5")
    assert defaults.load_frame_model() == ("", 56, "12.5")


@pytest.mark.parametrize("key,frames,fps,want", [
    ("gone", "81", "24", ("", 81, "24")), ("ltx", "80", "24", ("ltx", 81, "24")),
    ("ltx", "junk", "junk", ("ltx", 81, "24")), ("h3", "junk", "", ("h3", 73, "24")),
    ("custom", "0", "-3", ("custom", 81, "24")), ("custom", "-9", "0", ("custom", 81, "24")),
    ("wan22_14b", "9" * 5000, "nan", ("wan22_14b", 81, "24")), ("", "7", "16 fps", ("", 7, "16"))])
def test_damaged_settings_give_a_usable_model(ini, key, frames, fps, want):
    st = ini()
    st.setValue("frame_model/key", key)
    st.setValue("frame_model/frames", frames)
    st.setValue("frame_model/custom_fps", fps)
    assert defaults.load_frame_model() == want


# ------------------------------------------------------------------ the commands
def info_30(**kw):
    kfs = [float(k) for k in range(0, 60)]
    return VideoInfo(**{**dict(path="in.mp4", width=160, height=96, fps=30.0, duration=60.0, container=MP4,
                               codec="h264", rate="30/1", keyframes=kfs, keyframe_dts={k: k for k in kfs},
                               has_audio=True, audio_codec="aac", audio_rate=48000), **kw})


def test_the_encoding_command_stops_at_the_count():
    info, s = info_30(), exact("16", 81)
    for cmd in build_commands(info, 2.5, 2.5 + 81 / 16, "o.mp4", s):
        assert value(cmd, "-frames:v") == "81"
        assert float(value(cmd, "-t")) == pytest.approx(81.5 / 16)
        assert f"trim=end={0.5 + 81.5 / 16 - 0.001:.6f}" in value(cmd, "-vf")
    for dec, enc in build_piped_commands(info, 2.5, 2.5 + 81 / 16, "o.mp4", s, 0, False, SIZE, SIZE):
        assert "-frames:v" not in dec and value(enc, "-frames:v") == "81"
        assert float(value(dec, "-t")) == pytest.approx(81.5 / 16) == float(value(enc, "-t"))
        assert f"trim=end={0.5 + 81.5 / 16 - 0.001:.6f}" in value(dec, "-vf")


def test_without_a_count_or_a_rate_nothing_changes():
    info = info_30()
    for fps in ("24", None):
        plain = ExportSettings(mode="nvenc", fps=fps)
        for frames in (None, 0):
            s = ExportSettings(mode="nvenc", fps=fps, frames=frames)
            assert build_commands(info, 1.5, 4.0, "o.mp4", s) == build_commands(info, 1.5, 4.0, "o.mp4", plain)
    s = ExportSettings(mode="nvenc", fps=None, frames=81)
    assert "-frames:v" not in build_command(info, 1.5, 4.0, "o.mp4", s)
    job = make_export_job(info, 1.5, 4.0, "o.mp4", ExportSettings(mode="nvenc"))
    assert job.finish is None


def test_a_lossless_command_ignores_the_count():
    info = info_30()
    want = build_commands(info, 1.0, 4.0, "o.mp4", ExportSettings(mode="lossless"))
    assert build_commands(info, 1.0, 4.0, "o.mp4", ExportSettings(mode="lossless", fps="30", frames=90)) == want
    # (the finished file is counted all the same: the source can lack a frame)
    assert make_export_job(info, 1.0, 4.0, "o.mp4", ExportSettings(mode="lossless", fps="30", frames=90)).finish
    assert make_export_job(info, 1.0, 4.0, "o.mp4", ExportSettings(mode="lossless")).finish is None


def test_png_frames_ignore_the_count(tmp_path):
    info, s = info_30(), exact("16", 5)
    assert frames_settings(s).frames is None
    plain = ExportSettings(mode="nvenc")
    assert build_frames_command(info, 1.0, 2.0, "d", "c", s) == build_frames_command(info, 1.0, 2.0, "d", "c", plain)
    a, b = (build_piped_commands(info, 1.0, 2.0, "d", x, 0, False, SIZE, SIZE, start_number=30) for x in (s, plain))
    assert "-frames:v" not in a[0][1] and value(a[0][0], "-t") == value(b[0][0], "-t")
    s.repair = repair_for(info)
    assert make_frames_job(info, 1.0, 2.0, str(tmp_path), "c", s).limit is None


# ------------------------------------------------------------------ what an entry is exported with
def test_an_entry_overrides_the_rate_and_count():
    info, base = info_30(), ExportSettings(mode="nvenc", fps="60", frames=7, cq=30)
    s = entry_settings(info, ClipEntry(1.0, 1 + 81 / 16, out_fps="16", out_frames=81), base, True)
    assert (s.mode, s.fps, s.frames, s.cq) == ("nvenc", "16", 81, 30)
    s = entry_settings(info, ClipEntry(1.0, 2.5), base, True)
    assert (s.mode, s.fps, s.frames) == ("nvenc", "60", None)      # (a count belongs to the clip it was made for)


def test_an_entry_is_cut_losslessly_only_at_its_own_rate():
    def mode(info, e, allow=True):
        return entry_settings(info, e, ExportSettings(), allow).mode

    e = ClipEntry(1.0, 4.0, out_fps="30", out_frames=90)
    assert mode(info_30(), e) == "lossless" and mode(info_30(), e, False) == "nvenc"
    assert mode(info_30(), ClipEntry(1.0, 4.0, out_fps="24", out_frames=72)) == "nvenc"
    assert mode(info_30(), ClipEntry(1.0, 4.0)) == "lossless"          # (without a count the rate says nothing)
    assert mode(info_30(), ClipEntry(1.0, 4.0, hflip=True, out_fps="30", out_frames=90)) == "nvenc"
    assert mode(info_30(min_gap=0.01), e) == "nvenc"                   # a variable frame rate
    # An extra last frame is hidden from players, but it is in the file's frame count.
    assert mode(info_30(open_cuts={4.0: 4.05}), e) == "nvenc"
    assert mode(info_30(open_cuts={4.0: 4.05}), ClipEntry(1.0, 4.0)) == "lossless"
    # The video ends before the clip does.
    late = ClipEntry(58.0, 61.0, out_fps="30", out_frames=90)
    assert mode(info_30(), late) == "nvenc" and mode(info_30(), ClipEntry(58.0, 61.0)) == "lossless"
    assert exact_lossless_ok(info_30(), 57.0, 60.0, "30")


@needs_ffmpeg
def test_a_lossless_cut_at_the_same_rate_has_the_count(video, tmp_path):
    info = video("23.976", "mp4", "-c:v", "libx264", "-x264-params", "open-gop=0:scenecut=0")
    start, out = info.keyframes[1], tmp_path / "o.mp4"
    e = ClipEntry(start, nominal(start, 72, "24"), out_fps="24", out_frames=72)
    s = entry_settings(info, e, ExportSettings(), True)
    assert s.mode == "lossless"
    got = _run_job(cpu_job(info, e.start, e.end, str(out), s), timeout=60)
    assert got and got[0][0] and count_frames(str(out)) == 72 == shown(str(out))


# ------------------------------------------------------------------ real exports
@needs_ffmpeg
@pytest.mark.parametrize("ext", ["mp4", "mkv"])
@pytest.mark.parametrize("rate", RATES)
def test_the_reencode_has_exactly_the_frames(video, tmp_path, rate, ext):
    info = video(rate, ext)
    fd = info.frame_duration
    for fps, n in COUNTS:
        for i in (0, 1, 13, 37):
            start = info.start_time + i * fd
            if ext == "mkv":
                start = int(start * 1000 + 1e-6) / 1000       # (as the app gives it: _cut_time)
            got, job = export_clip(info, start, n, fps, tmp_path / "o.mp4")
            assert (got, job.warning) == (n, ""), (fps, n, i)


@needs_ffmpeg
@pytest.mark.parametrize("ext", ["mp4", "mkv"])
@pytest.mark.parametrize("rate", RATES)
def test_the_piped_route_has_exactly_the_frames(video, tmp_path, rate, ext):
    info = video(rate, ext)
    for fps, n in COUNTS[:2]:
        for i in (0, 13):
            start = info.start_time + i * info.frame_duration
            if ext == "mkv":
                start = int(start * 1000 + 1e-6) / 1000
            got, job = export_clip(info, start, n, fps, tmp_path / "o.mp4", repair=True)
            assert (got, job.warning, job.frames, job.expected) == (n, "", n, n), (fps, n, i)


@needs_ffmpeg
@pytest.mark.parametrize("repair", [False, True], ids=["plain", "piped"])
def test_a_25_fps_matroska_keeps_its_last_frame(video, tmp_path, repair):
    """With the length 1 ms short, as other fixed-length clips of a Matroska are cut, this one had 120."""
    got, job = export_clip(video("25", "mkv"), 0.48, 121, "24", tmp_path / "o.mp4", repair)
    assert (got, job.warning) == (121, "")


@needs_ffmpeg
@pytest.mark.parametrize("repair", [False, True], ids=["plain", "piped"])
@pytest.mark.parametrize("audio", ["copy", "aac", "none"])
def test_every_start_gives_the_count(video, tmp_path, audio, repair):
    """In on each frame of a GOP: the output's frame grid is counted from the keyframe, so it lies differently
    under each of them."""
    info = video("25", "mp4")
    for i in range(24, 49, 5 if repair else 2):
        got, job = export_clip(info, i / 25, 17, "16", tmp_path / "o.mp4", repair, audio=audio)
        assert (got, job.warning) == (17, ""), i


@needs_ffmpeg
@pytest.mark.parametrize("repair", [False, True], ids=["plain", "piped"])
@pytest.mark.parametrize("rate,fps", [("12", "24"), ("30", "24000/1001"), ("23.976", "60"), ("30", "12.5")])
def test_other_rates_and_slower_sources(video, tmp_path, rate, fps, repair):
    info = video(rate, "mp4")
    for i in (0, 7):
        got, job = export_clip(info, i * info.frame_duration, 41, fps, tmp_path / "o.mp4", repair)
        assert (got, job.warning) == (41, ""), i


@needs_ffmpeg
@pytest.mark.parametrize("repair", [False, True], ids=["plain", "piped"])
@pytest.mark.parametrize("ext,codec,sound", [("ts", (), "aac"), ("avi", ("-c:v", "libx264", "-bf", "0"), "ac3"),
                                             ("flv", (), "aac")])
def test_other_containers(video, tmp_path, ext, codec, sound, repair):
    info = video("30", ext, *codec, sound=sound)
    # (Only the first GOP of the .ts: ffmpeg 6.1 seeks a GOP late in one without sound, whatever the length,
    # which is what test_reencode_seek.py is about.)
    for i in (0, 11) if ext == "ts" else (0, 11, 40):
        got, job = export_clip(info, info.start_time + i / 30, 49, "16", tmp_path / "o.mp4", repair)
        assert (got, job.warning) == (49, ""), i


@needs_ffmpeg
@pytest.mark.parametrize("repair", [False, True], ids=["plain", "piped"])
@pytest.mark.parametrize("rate", ["23.976", "25", "30", "59.94"])
def test_the_longest_clip_that_fits_reaches_the_end(video, tmp_path, rate, repair):
    info = video(rate, "mp4", length=3)
    for start in (info.start_time, info.start_time + 7 * info.frame_duration):
        for fps in ("16", "24"):
            n = frames_that_fit(model("custom"), fps, info.end_time - start)
            got, job = export_clip(info, start, n, fps, tmp_path / "o.mp4", repair)
            assert (got, job.warning) == (n, ""), (start, fps)


@needs_ffmpeg
@pytest.mark.parametrize("repair", [False, True], ids=["plain", "piped"])
def test_a_clip_that_comes_out_short_is_saved_with_a_warning(video, tmp_path, repair):
    info = video("30", "mp4", length=3)
    got, job = export_clip(info, 2.0, 81, "16", tmp_path / "o.mp4", repair)
    assert got == 16 and job.warning == "The clip has 16 frames instead of 81."
    assert job.warning.startswith(FRAMES_OFF_PREFIX)


@needs_ffmpeg
def test_frames_are_counted_without_a_header_count(video, tmp_path):
    info = video("25", "mkv")
    with av.open(info.path) as c:
        assert c.streams.video[0].frames == 0
    assert count_frames(info.path) == shown(info.path) == 25 * SECONDS
    assert frames_off(info.path, 25 * SECONDS) == ""
    assert frames_off(info.path, 7) == f"The clip has {25 * SECONDS} frames instead of 7."
    assert frames_off(str(tmp_path / "gone.mp4"), 7).startswith(FRAMES_OFF_PREFIX)


# ------------------------------------------------------------------ the batch and the list
@needs_ffmpeg
def test_a_batch_tells_which_clips_to_check(ini, video, tmp_path, monkeypatch):
    monkeypatch.setattr(cliplist, "make_export_job", cpu_job)
    info = video("30", "mp4", length=3)
    clips = ClipList(info.path)
    good = ClipEntry(0.5, nominal(0.5, 17, "16"), out_fps="16", out_frames=17)
    short = [ClipEntry(t, nominal(t, 81, "16"), out_fps="16", out_frames=81) for t in (1.0, 2.0)]
    clips.entries = [good, *short, ClipEntry(0.5, 1.5)]
    batch, ended = BatchExport(), []
    batch.finished.connect(lambda *a: ended.append(a))

    def run_all():
        ended.clear()
        batch.add(info, clips, clips.entries, ExportSettings(mode="nvenc"), False, str(tmp_path))
        while not ended:
            APP.processEvents()

    run_all()
    assert ended == [(4, 0, False)] and all(e.status == DONE for e in clips)
    assert batch.warned == 2 and batch.first_warning == short[0].error == "The clip has 32 frames instead of 81."
    assert good.error == "" and count_frames(good.out_path) == 17
    panel = ClipListPanel()
    panel.set_clips(clips.entries)
    status = [panel.tree.topLevelItem(i).text(5) for i in range(4)]
    assert status == ["saved", "saved, check", "saved, check", "saved"]
    assert "instead of 81" in panel.tree.topLevelItem(1).toolTip(5) and panel.tree.topLevelItem(1).text(4) == "81f"
    clips.entries = [good]
    run_all()
    assert ended == [(1, 0, False)] and (batch.warned, batch.first_warning) == (0, "")


def test_other_warnings_are_not_frame_counts():
    for text in (export.TRACKS_DROPPED, export.EXTRA_FRAME):
        assert FRAMES_OFF_PREFIX not in text
    panel, e = ClipListPanel(), ClipEntry(0.0, 1.0, status=DONE, error=export.TRACKS_DROPPED)
    panel.set_clips([e])
    assert panel.tree.topLevelItem(0).text(5) == "saved"
    assert Fraction(framegrid.rate_text("16")) == 16 and framegrid.rate_text("30000/1001") == "29.97"


def test_a_single_frame_is_never_cut_losslessly():
    assert not exact_lossless_ok(info_30(), 1.0, 1.0 + 1 / 30, "30")
    assert exact_lossless_ok(info_30(), 1.0, 1.0 + 2 / 30, "30")


@needs_ffmpeg
def test_a_lossless_cut_that_lacks_a_frame_is_told(tmp_path):
    """Frames dropped by the recording: the average rate still looks right, and only the file shows it."""
    src = str(tmp_path / "vfr.mp4")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=160x96:rate=24:duration=120",
                    "-vf", "select='not(between(n,60,64))'", "-fps_mode", "vfr", "-c:v", "libx264", "-preset", "ultrafast",
                    "-bf", "0", "-g", "1000", "-force_key_frames", "2,6.03", src], check=True)
    info = probe(src)
    e = ClipEntry(2.0, nominal(2.0, 97, "24"), out_fps="24", out_frames=97)
    s = entry_settings(info, e, ExportSettings(), True)
    assert s.mode == "lossless"
    out = str(tmp_path / "o.mp4")
    job = make_export_job(info, e.start, e.end, out, s)
    got = _run_job(job, timeout=60)
    assert got and got[0][0], got
    assert count_frames(out) == 92
    assert job.warning.startswith(FRAMES_OFF_PREFIX + "92 frames instead of 97.") and "re-encode" in job.warning


def test_the_count_warning_is_found_behind_another():
    panel = ClipListPanel()
    panel.set_clips([ClipEntry(0.0, 1.0, status=DONE,
                               error=f"{export.TRACKS_DROPPED} {FRAMES_OFF_PREFIX}23 frames instead of 24.")])
    assert panel.tree.topLevelItem(0).text(5) == "saved, check"
