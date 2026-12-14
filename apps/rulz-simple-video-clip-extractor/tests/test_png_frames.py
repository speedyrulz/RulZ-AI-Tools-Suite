"""Every frame of a clip as PNG: the ffmpeg commands, the frames a real run writes, the folder naming,
the size estimate and the clean-up of a cancelled or failed run.

Run with:  python -m pytest tests   (from the app folder, inside its .venv).
CPU only: ffmpeg decodes and writes PNG; nothing here encodes with NVENC or touches a GPU.
"""
import os
import time
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from test_core import APP, SAMPLE, _run_job, make_video  # noqa: F401  (sets up Qt, settings, sys.path)

from simplecut.decoder import Decoder, rgb_reformat_args  # noqa: E402
from simplecut.export import colour_matrix  # noqa: E402
from simplecut.export import (ExportSettings, build_frames_command, build_piped_commands,  # noqa: E402
                              frames_pattern, frames_start_number, make_frames_job)
from simplecut.frames import (FramesItem, FramesRun, count_written, estimate_bytes, fmt_bytes,  # noqa: E402
                              frame_size, make_folder, remove_written, unique_dir)
from simplecut.probe import have_ffmpeg, probe  # noqa: E402

needs_ffmpeg = pytest.mark.skipif(not have_ffmpeg(), reason="ffmpeg/ffprobe not on PATH")


def settings_with(**kw):
    return ExportSettings(mode="nvenc", **kw)


def png_names(folder):
    return sorted(n for n in os.listdir(folder) if n.lower().endswith(".png"))


@pytest.fixture(scope="module")
def sample_info():
    if not have_ffmpeg():
        pytest.skip("ffmpeg/ffprobe not on PATH")
    return probe(SAMPLE)


# ------------------------------------------------------------------ the command
def test_command_has_no_gpu_no_fps_filter_and_passes_every_frame(sample_info, tmp_path):
    info = sample_info
    t0 = info.start_time
    # quick export's own default is 24 fps: it must not reach the PNG command
    s = settings_with(fps="24", rotation=90, hflip=True, crop=(10, 20, 200, 100), out_size=(100, 50))
    cmd = build_frames_command(info, t0 + 1.0, t0 + 2.0, str(tmp_path), "clip", s)
    assert "-hwaccel" not in cmd and "cuda" not in cmd
    vf = cmd[cmd.index("-vf") + 1]
    assert "fps=" not in vf
    assert cmd[cmd.index("-fps_mode") + 1] == "passthrough"
    assert cmd[cmd.index("-start_number") + 1] == "30"      # 1 s at 30 fps
    assert cmd[cmd.index("-c:v") + 1] == "png" and cmd[cmd.index("-f") + 1] == "image2"
    assert "-an" in cmd and cmd[cmd.index("-map") + 1] == "0:v:0"
    assert cmd[-1] == frames_pattern(str(tmp_path), "clip") and cmd[-1].endswith("clip_f%06d.png")
    # the picture settings, in clip export's order, then RGB with the source's matrix and range
    parts = vf.split(",")
    assert parts[:4] == ["transpose=1", "hflip", "crop=200:100:10:20", "scale=100:50:flags=lanczos"]
    assert parts[-2].startswith("scale=flags=accurate_rnd+full_chroma_int:in_color_matrix=bt709")
    assert "in_range=limited:out_range=full" in parts[-2] and parts[-1] == "format=rgb24"
    assert cmd.index("-progress") < cmd.index("-i")


def test_command_seeks_like_the_reencode_export(sample_info, tmp_path):
    info = sample_info
    cmd = build_frames_command(info, info.start_time + 1.5, info.start_time + 2.5, str(tmp_path), "c", settings_with())
    i = cmd.index("-i")
    assert cmd[i - 2] == "-ss" and cmd[i + 2] == "-ss" and cmd[i + 4] == "-t"
    assert float(cmd[i + 5]) == pytest.approx(1.0)
    assert float(cmd[i - 1]) <= 1.5 and float(cmd[i - 1]) + float(cmd[i + 3]) == pytest.approx(1.5, abs=1e-5)


def test_start_number_is_the_frame_number_the_s_key_uses(sample_info):
    info = sample_info
    assert frames_start_number(info, info.start_time) == 0
    assert frames_start_number(info, info.start_time + 2.0) == round(2.0 * info.fps)
    assert frames_start_number(info, info.start_time - 5) == 0   # (never negative)


def test_a_percent_sign_in_a_name_is_escaped_for_the_pattern(tmp_path):
    p = frames_pattern(str(tmp_path / "100%"), "a%b")
    assert p.endswith("a%%b_f%06d.png") and "100%%" in p


def test_lut_gets_rgb_made_with_the_source_matrix_and_runs_in_its_folder(sample_info, tmp_path):
    # (ffmpeg's own conversion in front of lut1d would be BT.601; the preview uses the source's matrix)
    lut = tmp_path / "match_ab12.cube"
    lut.write_text("x")
    s = settings_with(lut_path=str(lut), crop=(0, 0, 320, 180))
    cmd = build_frames_command(sample_info, 0.0, 1.0, str(tmp_path), "c", s)
    parts = cmd[cmd.index("-vf") + 1].split(",")
    assert parts[0] == "crop=320:180:0:0"
    assert parts[1].startswith("scale=") and f"in_color_matrix={colour_matrix(sample_info)}" in parts[1]
    assert "out_range=full" in parts[1] and parts[2] == "format=rgb24"
    assert parts[3].startswith("lut1d=file='match_ab12.cube'") and parts[-1] == "format=rgb24"
    job = make_frames_job(sample_info, 0.0, 1.0, str(tmp_path), "c", s)
    assert job.proc.workingDirectory() == str(lut.parent) or os.path.samefile(job.proc.workingDirectory(), lut.parent)


# ------------------------------------------------------------------ real runs
@needs_ffmpeg
def test_run_writes_exactly_the_frames_between_in_and_out(sample_info, tmp_path):
    info = sample_info
    t0 = info.start_time
    start, end = t0 + 30 / info.fps, t0 + 60 / info.fps
    out = tmp_path / "frames"
    out.mkdir()
    job = make_frames_job(info, start, end, str(out), "test_pattern", settings_with(fps="24"))
    got = _run_job(job, timeout=60)
    assert got and got[0][0], got
    names = png_names(out)
    assert names == [f"test_pattern_f{n:06d}.png" for n in range(30, 60)]
    # the first PNG is the frame the preview decoder shows, as the S key would save it
    dec = Decoder(SAMPLE)
    try:
        dec.seek(start)
        f = dec.current
        assert round((f.time - t0) * info.fps) == 30
        want = f.reformat(format="rgb24", **rgb_reformat_args(f)).to_ndarray().astype(int)
    finally:
        dec.close()
    have = np.asarray(Image.open(out / names[0]).convert("RGB")).astype(int)
    assert have.shape == want.shape
    assert np.abs(have - want).mean() < 2


@needs_ffmpeg
def test_colour_match_frames_look_like_the_preview(sample_info, tmp_path):
    from simplecut.colormatch import apply_tables, write_cube_1d
    info = sample_info
    t0 = info.start_time
    start, end = t0 + 30 / info.fps, t0 + 32 / info.fps
    ramp = np.arange(256)
    tables = np.stack([np.clip(ramp * 1.2, 0, 255), ramp, 255 - ramp]).astype(np.uint8)
    out = tmp_path / "frames"
    out.mkdir()
    job = make_frames_job(info, start, end, str(out), "lut", settings_with(lut_path=write_cube_1d(tables)))
    got = _run_job(job, timeout=60)
    assert got and got[0][0], got
    dec = Decoder(SAMPLE)
    try:
        dec.seek(start)
        f = dec.current
        want = apply_tables(f.reformat(format="rgb24", **rgb_reformat_args(f)).to_ndarray(), tables).astype(int)
    finally:
        dec.close()
    have = np.asarray(Image.open(out / png_names(out)[0]).convert("RGB")).astype(int)
    assert np.abs(have - want).mean() < 2


@needs_ffmpeg
def test_crop_and_rotation_give_the_expected_size(sample_info, tmp_path):
    info = sample_info
    out = tmp_path / "f"
    out.mkdir()
    # rotated 90 degrees the 1280x720 frame is 720x1280; the crop is in that rotated frame
    s = settings_with(rotation=90, crop=(100, 200, 300, 400))
    got = _run_job(make_frames_job(info, info.start_time, info.start_time + 3 / info.fps, str(out), "v", s), 60)
    assert got and got[0][0], got
    assert png_names(out) == ["v_f000000.png", "v_f000001.png", "v_f000002.png"]
    assert Image.open(out / "v_f000000.png").size == (300, 400)
    assert frame_size(info, s) == (300, 400)


@needs_ffmpeg
def test_scale_to_size_and_a_percent_in_the_folder_name(sample_info, tmp_path):
    out = tmp_path / "50% done"
    out.mkdir()
    s = settings_with(crop=(0, 0, 640, 360), out_size=(320, 180))
    got = _run_job(make_frames_job(sample_info, 0.0, 2 / sample_info.fps, str(out), "a%b", s), 60)
    assert got and got[0][0], got
    assert png_names(out) == ["a%b_f000000.png", "a%b_f000001.png"]
    assert Image.open(out / "a%b_f000000.png").size == (320, 180)


@needs_ffmpeg
def test_variable_rate_video_gives_every_decoded_frame(tmp_path):
    """Frames at irregular times: none dropped or repeated, in order (no frame-rate filter)."""
    import subprocess
    import av
    path = str(tmp_path / "vfr.mp4")
    keep = [0, 1, 2, 3, 5, 6, 9, 10, 11, 14, 15, 16]      # source frames kept: irregular gaps between them
    sel = "+".join(f"eq(n\\,{n})" for n in keep)
    r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=160x96:rate=30:duration=1",
                        "-vf", f"select={sel}", "-fps_mode", "vfr", "-c:v", "mpeg4", path],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    with av.open(path) as c:
        times = [f.time for f in c.decode(video=0)]
    assert len(times) == len(keep) and len({round(b - a, 3) for a, b in zip(times, times[1:])}) > 1   # really variable
    info = probe(path)
    out = tmp_path / "o"
    out.mkdir()
    got = _run_job(make_frames_job(info, info.start_time, info.end_time, str(out), "vfr", settings_with(fps="24")), 60)
    assert got and got[0][0], got
    assert png_names(out) == [f"vfr_f{n:06d}.png" for n in range(len(keep))]
    # every file is its own decoded frame, in order (the test pattern moves from frame to frame)
    with av.open(path) as c:
        want = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
    for n, w in enumerate(want):
        have = np.asarray(Image.open(out / f"vfr_f{n:06d}.png").convert("RGB")).astype(int)
        assert np.abs(have - w.astype(int)).mean() < 6, n


# ------------------------------------------------------------------ the repair route
def _repair_export(w, h, rotation=0, flip=False):
    from simplecut.repair.core.params import Corrections
    from simplecut.repair.export import RepairExport
    from simplecut.repair.pipeline import RepairSettings, RepairState
    c = Corrections()
    c.horizon.enabled, c.horizon.angle = True, 3.0
    st = RepairState.build(RepairSettings(c, 0, False), w, h, 0)
    return RepairExport(st, rotation, flip, 0, (w, h))


def test_repair_route_builds_png_commands_without_fps_gpu_or_yuv(sample_info, tmp_path):
    info = sample_info
    rx = _repair_export(info.width, info.height)
    s = settings_with(fps="24", repair=rx, crop=(0, 0, 400, 300), out_size=(200, 150))
    pattern = frames_pattern(str(tmp_path), "clip")
    pairs = build_piped_commands(info, 1.0, 2.0, pattern, s, rx.base_rotation, rx.base_flip,
                                 rx.in_size, rx.out_size, False, start_number=30)
    assert len(pairs) == 1                                    # one attempt: no GPU decoding to fall back from
    dec, enc = pairs[0]
    assert "-hwaccel" not in dec and "-hwaccel" not in enc and "cuda" not in dec
    dvf = dec[dec.index("-vf") + 1]
    assert "fps=" not in dvf and dvf.endswith("format=rgb24")
    assert dec[dec.index("-fps_mode") + 1] == "passthrough" and dec[dec.index("-pix_fmt") + 1] == "rgb24"
    assert "in_color_matrix=bt709:in_range=limited:out_range=full" in dvf
    evf = enc[enc.index("-vf") + 1]
    assert "fps=" not in evf and evf.split(",")[0] == "crop=400:300:0:0" and evf.endswith("format=rgb24")
    assert "yuv" not in evf and "nvenc" not in " ".join(enc)
    assert enc[enc.index("-fps_mode") + 1] == "passthrough" and enc[enc.index("-start_number") + 1] == "30"
    assert enc[enc.index("-c:v") + 1] == "png" and enc[enc.index("-f", enc.index("-c:v")) + 1] == "image2"
    assert enc[-1] == pattern and "-an" in enc and "-c:a" not in enc
    assert enc[enc.index("-pix_fmt") + 1] == "rgb24"
    with pytest.raises(ValueError):                           # (PNG frames never travel as yuv)
        build_piped_commands(info, 1.0, 2.0, pattern, s, 0, False, rx.in_size, rx.out_size, True, start_number=0)


def test_repair_job_for_frames_is_rgb_even_when_yuv_would_do(sample_info, tmp_path):
    from simplecut.repair.export import PipedExportJob
    info = sample_info
    rx = _repair_export(info.width, info.height)
    assert rx.yuv_ok()      # a plain export of this repair would use yuv420p planes
    job = make_frames_job(info, 0.0, 1.0, str(tmp_path), "c", settings_with(repair=rx))
    assert isinstance(job, PipedExportJob) and job.yuv is False and len(job.attempts) == 1
    assert job.expected == round(info.fps)    # the source's own rate, not Quick export's 24


@needs_ffmpeg
def test_repair_route_writes_every_frame(tmp_path):
    """The Python stage corrects each frame and ffmpeg writes numbered PNGs (CPU decode, no NVENC)."""
    path = make_video(str(tmp_path / "src.mp4"), n=30, fps=25, gop=10)
    info = probe(path)
    rx = _repair_export(info.width, info.height)
    out = tmp_path / "rep"
    out.mkdir()
    start, end = info.start_time + 5 / info.fps, info.start_time + 15 / info.fps
    job = make_frames_job(info, start, end, str(out), "src", settings_with(fps="24", repair=rx))
    got = _run_job(job, timeout=90)
    assert got and got[0][0], got
    assert png_names(out) == [f"src_f{n:06d}.png" for n in range(5, 15)]
    assert Image.open(out / "src_f000005.png").size == rx.out_size


# ------------------------------------------------------------------ folders, estimate, clean-up
def test_make_folder_is_unique_for_names_with_dots(tmp_path):
    base = str(tmp_path / "my.clip_00-00-01.000_f30_frames")
    assert unique_dir(base) == base
    a = make_folder(base)
    assert a == base and os.path.isdir(a)
    assert unique_dir(base) == base + "_1"
    b = make_folder(base)
    assert b == base + "_1"
    assert make_folder(base) == base + "_2"


def test_size_estimate(sample_info):
    info = sample_info
    n = round(2.0 * info.fps)
    assert estimate_bytes(info, 0, 2.0, settings_with()) == int(n * 1280 * 720 * 3 * 0.5)
    assert frame_size(info, settings_with(rotation=90)) == (720, 1280)
    assert frame_size(info, settings_with(crop=(0, 0, 100, 60), out_size=(50, 30))) == (50, 30)
    assert fmt_bytes(1536) == "1.5 KB" and fmt_bytes(10) == "10 bytes" and fmt_bytes(3 * 1024 ** 3) == "3.0 GB"


def test_remove_written_deletes_only_its_own_pngs(tmp_path):
    folder = tmp_path / "f"
    folder.mkdir()
    for n in range(3):
        (folder / f"clip_f{n:06d}.png").write_bytes(b"x")
    (folder / "clip_notes.txt").write_text("keep")
    (folder / "other_f000001.png").write_bytes(b"x")
    assert count_written(str(folder), "clip") == 3
    assert remove_written(str(folder), "clip") == 3
    assert sorted(os.listdir(folder)) == ["clip_notes.txt", "other_f000001.png"]   # not empty: the folder stays
    # an empty folder is removed with its files
    empty = tmp_path / "e"
    empty.mkdir()
    (empty / "clip_f000000.png").write_bytes(b"x")
    remove_written(str(empty), "clip")
    assert not empty.exists()


def _wait(run, timeout=90):
    got = []
    run.finished.connect(lambda *a: got.append(a))
    end = time.time() + timeout
    return got, end


@needs_ffmpeg
def test_run_writes_a_folder_per_clip_and_reports_a_failed_one(sample_info, tmp_path):
    info = sample_info
    t0 = info.start_time
    items = [FramesItem(info, t0, t0 + 5 / info.fps, settings_with(), "clip_a_frames"),
             FramesItem(info, t0 + 1.0, t0 + 1.0 + 4 / info.fps, settings_with(crop=(0, 0, 64, 64)), "clip_b_frames"),
             # (two that cannot be written: a colour LUT file that is not there, and a source that is gone)
             FramesItem(info, t0 + 2.0, t0 + 2.0 + 4 / info.fps,
                        settings_with(lut_path=str(tmp_path / "missing.cube")), "clip_c_frames"),
             FramesItem(replace(info, path=str(tmp_path / "gone.mp4")), t0, t0 + 1.0, settings_with(), "clip_d_frames")]
    run = FramesRun(items, str(tmp_path))
    got, end = _wait(run)
    run.start()
    while not got and time.time() < end:
        APP.processEvents()
        time.sleep(0.01)
    assert got == [(9, 2, False)], got
    assert run.clips_saved == 2 and run.failed == 2 and run.first_failure.startswith("ffmpeg failed")
    assert sorted(os.listdir(tmp_path)) == ["clip_a_frames", "clip_b_frames"]   # the failed clips left no folder
    assert len(png_names(tmp_path / "clip_a_frames")) == 5 and len(png_names(tmp_path / "clip_b_frames")) == 4
    assert run.last_folder.endswith("clip_b_frames")


@needs_ffmpeg
def test_cancel_removes_the_partial_frames_but_not_other_files(sample_info, tmp_path):
    info = sample_info
    folder_name = "clip_frames"
    # a long range with a slow filter chain, cancelled as soon as the first frames exist
    s = settings_with(out_size=(2560, 1440))
    run = FramesRun([FramesItem(info, info.start_time, info.end_time, s, folder_name)], str(tmp_path))
    got, end = _wait(run, 120)
    run.start()
    folder = tmp_path / folder_name
    # a stranger's file in the folder the job made must survive the clean-up
    deadline = time.time() + 60
    while time.time() < deadline and not (folder.exists() and png_names(folder)):
        APP.processEvents()
        time.sleep(0.01)
    assert folder.exists() and png_names(folder), "no frames written yet"
    (folder / "keep.txt").write_text("mine")
    run.cancel()
    while not got and time.time() < end:
        APP.processEvents()
        time.sleep(0.01)
    assert got and got[0][2] is True
    assert sorted(os.listdir(folder)) == ["keep.txt"]


def test_cancelled_run_with_no_job_is_a_no_op(sample_info, tmp_path):
    run = FramesRun([], str(tmp_path))
    run.cancel()          # not running
    assert not run.running
