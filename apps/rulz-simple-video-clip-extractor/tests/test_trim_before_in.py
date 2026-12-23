"""Re-encodes, PNG frames and the repair's decoder drop the frames between the keyframe and In ahead of the
costly filters, not after them. What they write must stay the same, frame for frame."""
from __future__ import annotations

import os
import subprocess

import pytest

from test_core import APP  # noqa: F401  (sets up Qt, the settings file and sys.path)

from simplecut import export  # noqa: E402
from simplecut.export import ExportSettings  # noqa: E402
from simplecut.probe import have_ffmpeg, probe  # noqa: E402

NO_WINDOW = 0x08000000 if os.name == "nt" else 0


@pytest.fixture(scope="module")
def clips(tmp_path_factory):
    if not have_ffmpeg():
        pytest.skip("ffmpeg / ffprobe not on PATH")
    d = tmp_path_factory.mktemp("trim")
    out = {}
    for name, extra in (("a.mp4", []), ("a.ts", []), ("a.mkv", []),
                        ("vfr.mp4", ["-vf", "select='not(eq(mod(n,7),3))'", "-fps_mode", "vfr"])):
        p = str(d / name)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=30:d=4",
                        "-f", "lavfi", "-i", "sine=d=4", *extra, "-c:v", "libx264", "-preset", "ultrafast",
                        "-pix_fmt", "yuv420p", "-g", "60", "-bf", "2", "-c:a", "aac", p],
                       check=True, creationflags=NO_WINDOW)
        out[name] = probe(p)
    return out


def _trims(cmd: list[str]) -> list[str]:
    return [f for f in cmd[cmd.index("-vf") + 1].split(",") if f.startswith("trim=start")] if "-vf" in cmd else []


def _hashes(cmd: list[str], cwd=None) -> str:
    """What the command makes, as a hash and time per frame (no NVENC needed)."""
    cmd = list(cmd)
    if "-c:v" in cmd:
        i = cmd.index("-c:v")
        end = cmd.index("-pix_fmt", i) if "-pix_fmt" in cmd[i:] else None
        del cmd[i:(end if end is not None else i + 2)]
    for flag in ("-movflags", "-g", "-start_number", "-f") if "-map" in cmd else ():
        while flag in cmd:
            i = cmd.index(flag)
            del cmd[i:i + 2]
    r = subprocess.run([*cmd[:-1], "-f", "framemd5", "-"], capture_output=True, text=True, cwd=cwd,
                       creationflags=NO_WINDOW)
    assert r.returncode == 0, r.stderr
    return "\n".join(x for x in r.stdout.splitlines() if x and not x.startswith("frame="))


def _md5_part(text: str) -> list[str]:
    return [x for x in text.splitlines() if x[:1].isdigit()]


@pytest.mark.parametrize("name", ["a.mp4", "a.ts", "a.mkv", "vfr.mp4"])
@pytest.mark.parametrize("rate", [None, "30", "24", "15", "60"])
def test_a_reencode_holds_the_same_frames_as_without_the_trim(clips, monkeypatch, name, rate):
    info = clips[name]
    s = ExportSettings(mode="nvenc", fps=rate, crop=(20, 10, 100, 160), out_size=(100, 80), rotation=90)
    for start in (0.0, 1.3, 1.0 + 1 / 30, 3.4):
        start += info.start_time
        new = export.build_command(info, start, start + 0.4, "x.mp4", s)
        with monkeypatch.context() as m:
            m.setattr(export, "skip_to_start", lambda *a: None)
            old = export.build_command(info, start, start + 0.4, "x.mp4", s)
        assert not _trims(old)
        assert len(_md5_part(_hashes(new))) > 3
        assert _md5_part(_hashes(new)) == _md5_part(_hashes(old)), (name, rate, start)


@pytest.mark.parametrize("name", ["a.mp4", "a.ts", "vfr.mp4"])
def test_png_frames_and_the_repair_decoder_too(clips, monkeypatch, name):
    info = clips[name]
    start = info.start_time + 1.3
    s = ExportSettings(mode="nvenc", fps="24")

    def commands():
        return [export.build_frames_command(info, start, start + 0.4, "d", "x", s),
                *(export.build_piped_commands(info, start, start + 0.4, "x.mp4", s, 90, True, (180, 320),
                                              (180, 320), yuv)[1][0] for yuv in (False, True))]

    new = commands()
    monkeypatch.setattr(export, "skip_to_start", lambda *a: None)
    for a, b in zip(new, commands()):
        assert len(_trims(a)) == 1 and not _trims(b)
        assert _md5_part(_hashes(a)) == _md5_part(_hashes(b)) != []


def test_where_the_trim_goes():
    def chain(*f, offset=1.5):
        f = list(f)
        export.skip_to_start(f, offset)
        return f

    t = "trim=start=1.499000"
    assert chain("crop=1", "lut1d=x") == [t, "crop=1", "lut1d=x"]
    assert chain("trim=end=3", "fps=24", "scale=1") == ["trim=end=3", "fps=24", t, "scale=1"]
    assert chain("scale=1", "fps=60") == ["scale=1", "fps=60"]      # the rate filter needs the frame before In
    assert chain("fps=24") == ["fps=24"] and chain() == []
    assert chain("crop=1", offset=0.0) == ["crop=1"] == chain("crop=1", offset=0.002)
