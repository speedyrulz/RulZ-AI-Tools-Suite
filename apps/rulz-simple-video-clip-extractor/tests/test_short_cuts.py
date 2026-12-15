"""Lossless clips of a few frames, between keyframes that are close together.

ffmpeg aims an input -ss 3/23 s early in MKV, FLV and AVI files with B-frames, and the app aims later by
as much. That time came off -t, which went below zero for a clip shorter than it: the export failed.
And FLV and AVI are searched by dts: an aim past the pts of In landed on the next keyframe."""
import hashlib
import os
import subprocess
import sys

import av
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simplecut.export import ExportSettings, build_command, has_extra_frame, hide_extra_frame  # noqa: E402
from simplecut.probe import have_ffmpeg, probe  # noqa: E402

pytestmark = pytest.mark.skipif(not have_ffmpeg(), reason="ffmpeg/ffprobe not on PATH")

X264 = ["-c:v", "libx264", "-g", "3", "-bf", "2", "-x264-params"]
KINDS = {"closed": [*X264, "scenecut=0:b-adapt=0"], "open": [*X264, "open-gop=1:scenecut=0:b-adapt=0"],
         "mpeg4": ["-c:v", "mpeg4", "-g", "3", "-bf", "2", "-q:v", "3"]}


def _run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert r.returncode == 0, r.stderr[-1500:]


def _frames(path):
    with av.open(path) as c:
        return [(hashlib.md5(f.to_ndarray().tobytes()).hexdigest(), f.key_frame) for f in c.decode(video=0)]


@pytest.mark.parametrize("fps", ["25", "30000/1001", "60"])
@pytest.mark.parametrize("source, kind, out", [
    ("mkv", "closed", "mkv"), ("mkv", "open", "mp4"), ("mkv", "mpeg4", "mkv"),
    ("flv", "closed", "flv"), ("flv", "open", "mp4"),
    ("avi", "closed", "avi"), ("avi", "open", "avi"), ("avi", "mpeg4", "avi")])
def test_a_clip_of_a_few_frames(tmp_path, source, kind, out, fps):
    path, clip = str(tmp_path / f"source.{source}"), str(tmp_path / f"clip.{out}")
    _run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size=160x96:rate={fps}:duration=1",
          "-f", "lavfi", "-i", "sine=duration=1:sample_rate=44100", *KINDS[kind], "-pix_fmt", "yuv420p",
          "-c:a", "libmp3lame", path])
    info, frames = probe(path), _frames(path)
    hashes = [h for h, _ in frames]
    keys = [n for n, (_, key) in enumerate(frames) if key]
    assert len(keys) == len(info.keyframes) > 6
    marks = list(zip(info.keyframes, keys))[:-1]      # (Out on the very last frame is another matter)
    for i in range(1, len(marks) - 1):
        for (end, last) in marks[i + 1:i + 3]:
            start, first = marks[i]
            _run(build_command(info, start, end, clip, ExportSettings(mode="lossless")))
            extra = has_extra_frame(info, end) and bool(hide_extra_frame(clip))     # ("": hidden)
            assert [h for h, _ in _frames(clip)] == hashes[first:last + extra], (first, last)
