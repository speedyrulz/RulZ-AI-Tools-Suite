"""Video clips (2.0.0): frame cutting with ffmpeg (video.py), the clip prompt, the engine and request, listing,
sharing a caption file, Export dataset and the features that leave clips out. No video file is committed:
the real-ffmpeg tests make theirs in a temporary folder and are skipped without ffmpeg."""
import base64
import os
import shutil
import subprocess
import threading
import time

import pytest
import requests
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage

from captioner import backend, config, export, folder_settings as fs, main_window, model as model_mod, video
from captioner.model import caption_clashes, collect_images

FF = video.have_ffmpeg()
needs_ffmpeg = pytest.mark.skipif(not FF, reason="ffmpeg and ffprobe are not on PATH")


# ------------------------------------------------------------------ a fake ffmpeg for the unit tests
class FakeProc:
    """What subprocess.Popen returns: `outputs` are consumed one per communicate()."""

    def __init__(self, script, args):
        self.args, self.script, self.killed = args, script, False
        self.returncode = 0
        self.gate = threading.Event()

    def communicate(self, timeout=None):
        return self.script(self, timeout)

    def kill(self):
        self.killed = True
        self.gate.set()


class FakeFfmpeg:
    """Replaces subprocess.Popen in video.py. ffprobe answers `probe_json`; each ffmpeg run gets the next of
    `frames` (bytes, or an Exception to raise from communicate)."""

    def __init__(self, monkeypatch, probe_json=b'{"streams":[{"duration":"2.0","width":320,"height":240}]}',
                 frames=(b"jpeg-a",), stderr=b""):
        self.probe_json, self.frames, self.stderr = probe_json, list(frames), stderr
        self.runs, self.procs = [], []
        monkeypatch.setattr(video, "have_ffmpeg", lambda: True)
        monkeypatch.setattr(video.shutil, "which", lambda name: name)
        monkeypatch.setattr(video.subprocess, "Popen", self.popen)

    def popen(self, args, **kw):
        assert kw.get("stdin") == subprocess.DEVNULL and isinstance(args, list)  # no shell, no console input
        self.runs.append(args)
        proc = FakeProc(self.script, args)
        self.procs.append(proc)
        return proc

    def script(self, proc, timeout):
        if os.path.basename(proc.args[0]) == "ffprobe":
            return self.probe_json, b""
        item = self.frames.pop(0) if len(self.frames) > 1 else self.frames[0]
        if isinstance(item, Exception):
            raise item
        return item, self.stderr

    def seeks(self):
        return [float(a[a.index("-ss") + 1]) for a in self.runs if os.path.basename(a[0]) == "ffmpeg"]


# ------------------------------------------------------------------ video.py: unit tests
def test_frame_times_are_segment_midpoints():
    assert video.frame_times(2.0, 4) == pytest.approx([0.25, 0.75, 1.25, 1.75])
    assert video.frame_times(10.0, 1) == [5.0]
    assert video.frame_times(0, 4) == [0.0] and video.frame_times(None, 4) == [0.0] and video.frame_times(-3, 2) == [0.0]
    assert max(video.frame_times(1.0, 8)) < 1.0  # never the very end


def test_frames_per_clip_is_clamped_to_1_8():
    assert [video.clamp_frames(x) for x in (0, 1, 4, 8, 9, 99, "5", "x", None)] == [1, 1, 4, 8, 8, 8, 5, 4, 4]
    assert len(video.frame_times(5.0, 50)) == 8


def test_the_six_trainer_formats_and_case():
    assert config.VIDEO_EXTS == {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}
    assert all(video.is_video(f"a/clip{e}") for e in (".MP4", ".Mov", ".webm", ".mkv", ".AVI", ".m4v"))
    assert not video.is_video("a/clip.png") and not video.is_video("a/clip.mp4.txt") and not video.is_video("clip")


def test_probe_prefers_the_stream_duration_then_the_container_then_the_frame_count():
    p = video.parse_probe
    assert p({"streams": [{"duration": "3.5", "width": 640, "height": 360}], "format": {"duration": "9.0"}}).duration == 3.5
    assert p({"streams": [{"duration": "N/A"}], "format": {"duration": "9.0"}}).duration == 9.0
    assert p({"streams": [{}], "format": {"duration": "N/A"}}).duration == 0
    got = p({"streams": [{"nb_frames": "300", "avg_frame_rate": "30000/1001"}], "format": {}})
    assert got.duration == pytest.approx(300 / (30000 / 1001))
    assert p({"streams": [{"nb_frames": "N/A", "avg_frame_rate": "0/0"}]}).duration == 0
    assert p({}).duration == 0 and p({"streams": []}).width == 0
    info = p({"streams": [{"duration": "1", "width": 320, "height": 240}]})
    assert (info.width, info.height) == (320, 240)


def test_unknown_duration_gives_one_frame_at_zero(monkeypatch):
    ff = FakeFfmpeg(monkeypatch, probe_json=b'{"streams":[{}],"format":{"duration":"N/A"}}', frames=(b"x",))
    assert video.extract_frames("c.mp4", 4, 256) == [b"x"]
    assert ff.seeks() == [0.0]


def test_no_ffmpeg_gives_the_install_hint_and_runs_nothing(monkeypatch):
    called = []
    monkeypatch.setattr(video, "have_ffmpeg", lambda: False)
    monkeypatch.setattr(video.subprocess, "Popen", lambda *a, **k: called.append(a))
    for call in (lambda: video.extract_frames("c.mp4", 4, 256), lambda: video.probe("c.mp4"),
                 lambda: video.middle_frame("c.mp4", 256)):
        with pytest.raises(RuntimeError) as e:
            call()
        assert str(e.value) == ("ffmpeg and ffprobe were not found on PATH. Install them "
                                "(winget install Gyan.FFmpeg) and restart.")
    assert called == []


def test_have_ffmpeg_needs_both_programs(monkeypatch):
    for found, want in (({"ffmpeg", "ffprobe"}, True), ({"ffmpeg"}, False), ({"ffprobe"}, False), (set(), False)):
        monkeypatch.setattr(video.shutil, "which", lambda name, found=found: name if name in found else None)
        assert video.have_ffmpeg() is want


def test_an_empty_frame_is_asked_for_again_a_little_earlier(monkeypatch):
    ff = FakeFfmpeg(monkeypatch, frames=(b"", b"", b"jpeg-b"))  # exit 0 with no bytes, twice
    assert video.extract_frames("c.mp4", 1, 256) == [b"jpeg-b"]
    t = 1.0  # the middle of a 2 s clip
    assert ff.seeks() == pytest.approx([t, t * 0.9, 0.0])


def test_a_frame_that_never_comes_raises_with_ffmpegs_text(monkeypatch):
    FakeFfmpeg(monkeypatch, frames=(b"",), stderr=b"moov atom not found")
    with pytest.raises(RuntimeError, match="moov atom not found"):
        video.extract_frames("c.mp4", 2, 256)


def test_identical_frames_are_dropped(monkeypatch):
    ff = FakeFfmpeg(monkeypatch, frames=(b"same", b"same", b"other", b"same"))
    assert video.extract_frames("c.mp4", 4, 256) == [b"same", b"other"]
    assert len(ff.seeks()) == 4


def test_ffmpeg_is_run_with_a_list_fast_seek_and_the_size_limit(monkeypatch):
    ff = FakeFfmpeg(monkeypatch, frames=(b"a", b"b"))
    video.extract_frames("my clip.mp4", 2, 500)
    run = [a for a in ff.runs if os.path.basename(a[0]) == "ffmpeg"][0]
    assert run.index("-ss") < run.index("-i") and run[run.index("-i") + 1] == "my clip.mp4"
    for flag in ("-nostdin", "-an", "-sn", "-dn", "-frames:v", "mjpeg", "image2pipe", "-loglevel"):
        assert flag in run
    assert run[run.index("-frames:v") + 1] == "1"
    vf = run[run.index("-vf") + 1]
    assert "min(iw,500)" in vf and "min(ih,500)" in vf  # never upscaled


def test_a_run_that_takes_too_long_is_killed(monkeypatch):
    calls = []

    def script(proc, timeout):
        if os.path.basename(proc.args[0]) == "ffprobe":
            return b'{"streams":[{"duration":"2"}]}', b""
        calls.append(timeout)
        if not proc.killed:
            raise subprocess.TimeoutExpired(proc.args, timeout)
        return b"", b""

    monkeypatch.setattr(video, "have_ffmpeg", lambda: True)
    monkeypatch.setattr(video.shutil, "which", lambda name: name)
    procs = []

    def popen(args, **kw):
        procs.append(FakeProc(script, args))
        return procs[-1]
    monkeypatch.setattr(video.subprocess, "Popen", popen)
    with pytest.raises(RuntimeError, match="took longer than"):
        video.extract_frames("c.mp4", 1, 256)
    ffmpeg_proc = [p for p in procs if os.path.basename(p.args[0]) == "ffmpeg"][0]
    assert ffmpeg_proc.killed and calls[0] == video.FRAME_TIMEOUT
    assert video._live == {}  # nothing is left in the registry


def test_kill_all_stops_a_running_frame_and_the_run_reports_a_stop(monkeypatch):
    started = threading.Event()

    def script(proc, timeout):
        if os.path.basename(proc.args[0]) == "ffprobe":
            return b'{"streams":[{"duration":"2"}]}', b""
        started.set()
        proc.gate.wait(10)  # ffmpeg working until it is killed
        proc.returncode = -9
        return b"", b"killed"

    monkeypatch.setattr(video, "have_ffmpeg", lambda: True)
    monkeypatch.setattr(video.shutil, "which", lambda name: name)
    monkeypatch.setattr(video.subprocess, "Popen", lambda args, **kw: FakeProc(script, args))
    out = []
    t = threading.Thread(target=lambda: out.append(_catch(lambda: video.extract_frames("c.mp4", 3, 256, tag="job"))))
    t.start()
    assert started.wait(5)
    video.kill_all("other")  # a different tag is left alone
    time.sleep(0.05)
    assert t.is_alive()
    video.kill_all("job")
    t.join(5)
    assert not t.is_alive() and isinstance(out[0], video.Cancelled)
    assert video._live == {} and video._killed == set()


def _catch(fn):
    try:
        return fn()
    except BaseException as e:  # noqa: BLE001
        return e


def test_cancel_is_checked_between_frames(monkeypatch):
    ff = FakeFfmpeg(monkeypatch, frames=(b"a", b"b", b"c"))
    stop = threading.Event()
    n = []

    def cancel():
        n.append(1)
        return len(n) > 2  # checked before the probe and before frame 1; the first frame is cut, then Stop
    with pytest.raises(video.Cancelled):
        video.extract_frames("c.mp4", 3, 256, cancel=cancel)
    assert len(ff.seeks()) == 1
    stop.set()
    with pytest.raises(video.Cancelled):
        video.extract_frames("c.mp4", 3, 256, cancel=stop)  # an Event works too


def test_split_clips_counts_what_it_leaves_out():
    kept, skipped = video.split_clips(["a.png", "b.mp4", "c.JPG", "d.webm"])
    assert kept == ["a.png", "c.JPG"] and skipped == 2
    assert video.split_clips([]) == ([], 0)
    rows, n = video.split_clips([0, 1, 2], lambda r: ["x.png", "y.mkv", "z.avi"][r])
    assert rows == [0] and n == 2


# ------------------------------------------------------------------ video.py: the real ffmpeg
def _make_clip(path, seconds=2, size="320x240", rate=10, codec=()):
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"testsrc=duration={seconds}:size={size}:rate={rate}",
           "-pix_fmt", "yuv420p", *codec, str(path)]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        pytest.skip("this ffmpeg cannot make a test clip: " + r.stderr.decode("utf-8", "replace")[:200])
    return str(path)


@needs_ffmpeg
def test_real_clip_gives_n_ordered_jpeg_frames_within_the_size(tmp_path):
    clip = _make_clip(tmp_path / "a.mp4")
    info = video.probe(clip)
    assert info.duration == pytest.approx(2.0, abs=0.2) and (info.width, info.height) == (320, 240)
    frames = video.extract_frames(clip, 4, 200)
    assert len(frames) == 4
    sizes = []
    for f in frames:
        assert f[:2] == b"\xff\xd8"  # a JPEG
        img = QImage.fromData(f)
        assert not img.isNull()
        sizes.append((img.width(), img.height()))
    assert all(max(s) <= 200 for s in sizes) and sizes[0] == (200, 150)
    assert len(set(frames)) == 4  # four different moments
    # in time order: the same frames, asked for one at a time at the times of the clip
    again = [video._grab(clip, t, 200, "t")[0] for t in video.frame_times(info.duration, 4)]
    assert frames == again
    big = video.extract_frames(clip, 2, 1000)  # a small clip is never upscaled
    assert QImage.fromData(big[0]).width() == 320
    assert [base64.b64decode(b) for b in video.frames_b64(clip, 2, 200)] == video.extract_frames(clip, 2, 200)


@needs_ffmpeg
def test_real_portrait_clip_limits_the_long_side(tmp_path):
    clip = _make_clip(tmp_path / "p.mp4", size="240x320")
    img = QImage.fromData(video.extract_frames(clip, 1, 100)[0])
    assert img.height() == 100 and img.width() in (75, 76)  # even widths


@needs_ffmpeg
def test_real_clip_with_fewer_pictures_than_frames_is_deduped(tmp_path):
    clip = _make_clip(tmp_path / "s.mp4", seconds=0.2)  # 2 pictures at 10 fps
    frames = video.extract_frames(clip, 4, 256)
    assert 1 <= len(frames) <= 2 and len(set(frames)) == len(frames)


@needs_ffmpeg
def test_real_webm_and_the_other_containers(tmp_path):
    for name, codec in (("a.webm", ["-c:v", "libvpx", "-b:v", "200k"]), ("a.mkv", []), ("a.avi", ["-c:v", "mpeg4"]),
                        ("a.mov", []), ("a.m4v", [])):
        clip = _make_clip(tmp_path / name, codec=codec)
        frames = video.extract_frames(clip, 3, 256)
        assert len(frames) == 3, name
        assert video.middle_frame(clip, 128)[:2] == b"\xff\xd8", name


@needs_ffmpeg
def test_real_file_that_is_no_video_raises(tmp_path):
    bad = tmp_path / "notes.mp4"
    bad.write_text("this is not a video", encoding="utf-8")
    with pytest.raises(RuntimeError):
        video.extract_frames(str(bad), 4, 256)
    with pytest.raises(RuntimeError):
        video.extract_frames(str(tmp_path / "missing.mp4"), 4, 256)


@needs_ffmpeg
def test_real_clip_in_a_folder_with_spaces_and_unicode(tmp_path):
    folder = tmp_path / "my clips é"
    folder.mkdir()
    clip = _make_clip(folder / "un clip.mp4")
    assert len(video.extract_frames(clip, 2, 256)) == 2


@needs_ffmpeg
def test_thumbnail_job_gives_the_middle_frame_and_a_null_image_when_it_fails(tmp_path, monkeypatch):
    clip = _make_clip(tmp_path / "t.mp4")
    img = model_mod._ThumbJob(clip, model_mod._ThumbSignals())._load()
    assert not img.isNull() and max(img.width(), img.height()) <= model_mod.THUMB_GEN
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"nope")
    assert model_mod._ThumbJob(str(bad), model_mod._ThumbSignals())._load().isNull()
    monkeypatch.setattr(video, "have_ffmpeg", lambda: False)  # no ffmpeg: a plain placeholder, never a crash
    assert model_mod._ThumbJob(clip, model_mod._ThumbSignals())._load().isNull()


def test_thumbnail_jobs_run_at_most_two_ffmpegs_at_once(monkeypatch):
    live, peak, lock = [0], [0], threading.Lock()

    def fake_extract(path, n, side, cancel=None, tag="frames"):
        with lock:
            live[0] += 1
            peak[0] = max(peak[0], live[0])
        time.sleep(0.05)
        with lock:
            live[0] -= 1
        return [b"\xff\xd8x"]
    monkeypatch.setattr(video, "extract_frames", fake_extract)
    ts = [threading.Thread(target=video.middle_frame, args=(f"c{i}.mp4", 64)) for i in range(8)]
    [t.start() for t in ts]
    [t.join(10) for t in ts]
    assert peak[0] == video.THUMB_SLOTS == 2


# ------------------------------------------------------------------ the request
class Resp:
    def __init__(self, status=200, text="", content="a clip of a dog"):
        self.status_code, self.text, self.headers, self.content = status, text, {}, content

    def json(self):
        return {"choices": [{"message": {"content": self.content}, "finish_reason": "stop"}]}


class Sess:
    def __init__(self, *replies):
        self.replies, self.bodies = list(replies), []

    def post(self, url, json=None, **kw):
        self.bodies.append(json)
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]


EP = {"url": "http://127.0.0.1:1/v1", "model": "default", "slots": 1, "name": "t"}
S = {"api_key": "", "max_tokens": 10, "thinking_budget": 0, "disable_thinking": True, "temperature": 0.1}


def test_a_list_of_frames_is_one_request_with_one_image_part_each_after_the_text():
    sess = Sess(Resp())
    backend.request_caption(EP, ["AAA", "BBB", "CCC"], "sys", "describe", S, sess)
    assert len(sess.bodies) == 1
    parts = sess.bodies[0]["messages"][-1]["content"]
    assert parts[0] == {"type": "text", "text": "describe"}
    assert [p["image_url"]["url"] for p in parts[1:]] == ["data:image/jpeg;base64," + x for x in ("AAA", "BBB", "CCC")]
    assert all(p["type"] == "image_url" for p in parts[1:])


def test_one_base64_string_is_still_one_image_part():
    sess = Sess(Resp())
    backend.request_caption(EP, "AAA", "", "hi", S, sess)
    parts = sess.bodies[0]["messages"][-1]["content"]
    assert len(parts) == 2 and parts[1]["image_url"]["url"] == "data:image/jpeg;base64,AAA"
    assert len(sess.bodies[0]["messages"]) == 1  # no system prompt: none sent


def test_a_server_refusing_several_images_says_so_and_is_not_retried():
    sess = Sess(Resp(500, "image input is not supported by this model"))
    with pytest.raises(backend.HTTPStatusError) as e:
        backend.request_with_retry(EP, ["a", "b", "c"], "", "hi", S, sess, wait=lambda d: False)
    msg = str(e.value)
    assert "refused 3 frames in one request" in msg and "Frames per clip = 1" in msg and "image input is not supported" in msg
    assert len(sess.bodies) == 1  # the same frames get the same answer
    assert not backend.is_retryable(e.value)


def test_one_frame_or_one_image_keeps_the_old_error_and_retry():
    one = Sess(Resp(500, "image input is not supported"), Resp())
    out = backend.request_with_retry(EP, ["a"], "", "hi", S, one, wait=lambda d: False)
    assert out[0] == "a clip of a dog" and len(one.bodies) == 2  # a 500 for one picture is retried as before
    with pytest.raises(backend.HTTPStatusError) as e:
        backend.request_caption(EP, "a", "", "hi", S, Sess(Resp(400, "bad request")))
    assert str(e.value) == "HTTP 400: bad request"
    with pytest.raises(backend.HTTPStatusError) as e:  # several frames, but nothing about images in the text
        backend.request_caption(EP, ["a", "b"], "", "hi", S, Sess(Resp(401, "unauthorized")))
    assert str(e.value) == "HTTP 401: unauthorized"


def test_clip_side_is_the_smaller_of_the_two_limits():
    assert backend.clip_side({"max_image_side": 1024, "video_max_side": 768}) == 768
    assert backend.clip_side({"max_image_side": 512, "video_max_side": 768}) == 512
    assert backend.clip_side({"max_image_side": 1024}) == 1024


# ------------------------------------------------------------------ the prompts and the engine
def _settings(folder=None, **kw):
    s = dict(config.DEFAULT_SETTINGS, single_line=True, prefix="", suffix="", trigger="", **kw)
    if folder is not None:
        s["folder_settings"] = {fs.key_of(folder): fs.new_entry(folder, system="FOLDER SYSTEM for {filename}",
                                                                user="FOLDER USER", prefix="[", suffix="]",
                                                                trigger="ohwx")}
    return s


def test_default_video_settings():
    d = config.DEFAULT_SETTINGS
    assert (d["video_frames"], d["video_max_side"]) == (4, 768)
    assert d["video_system"] == ("You caption short video clips for training text-to-video models. "
                                 "You are shown frames from one clip in time order.")
    assert d["video_user"] == "Write one caption for the whole clip: the subject, what happens, and how the camera moves."


def test_a_clip_gets_the_video_pair_and_an_image_in_the_same_folder_its_folder_prompt(tmp_path):
    s = _settings(tmp_path, video_system="VIDEO SYSTEM {folder}", video_user="VIDEO USER {filename} {trigger}")
    clip, img = str(tmp_path / "walk_cycle.mp4"), str(tmp_path / "dog.png")
    main_sys, main_user = "MAIN SYSTEM", "MAIN USER"
    sys_c, user_c, s_c = backend.fill_for_image(clip, main_sys, main_user, s)
    assert sys_c == f"VIDEO SYSTEM {tmp_path.name.replace('_', ' ')}" and user_c == "VIDEO USER walk cycle ohwx"
    assert (s_c["prefix"], s_c["suffix"], s_c["trigger"]) == ("[", "]", "ohwx")  # the folder's texts still apply
    sys_i, user_i, s_i = backend.fill_for_image(img, main_sys, main_user, s)
    assert sys_i == "FOLDER SYSTEM for dog" and user_i == "FOLDER USER"
    assert (s_i["prefix"], s_i["suffix"]) == ("[", "]")
    plain = _settings()  # no folder settings: the clip still ignores the main prompt
    assert backend.fill_for_image(clip, main_sys, main_user, plain)[:2] == (plain["video_system"], plain["video_user"])
    assert backend.fill_for_image(img, main_sys, main_user, plain)[:2] == (main_sys, main_user)


def test_compare_style_call_still_uses_the_video_pair_for_a_clip(tmp_path):
    s = _settings(tmp_path)
    got = backend.fill_for_image(str(tmp_path / "c.mkv"), "X", "Y", s, folder_prompts=False)
    assert got[:2] == (s["video_system"], s["video_user"])


def test_a_blank_video_user_message_falls_back_to_the_default(tmp_path):
    s = _settings(video_user="  ", video_system="")
    got = backend.fill_for_image(str(tmp_path / "c.mp4"), "X", "Y", s)
    assert got[0] == "" and got[1] == config.VIDEO_USER


def run_mixed(monkeypatch, paths, s, frames=None, seen=None):
    """A real CaptionEngine over `paths`; requests and encoders are fakes that record what they were given."""
    seen = {} if seen is None else seen
    monkeypatch.setattr(backend, "encode_image", lambda path, side: "IMG:" + os.path.basename(path))
    monkeypatch.setattr(video, "frames_b64",
                        frames or (lambda path, n, side, cancel=None: seen.setdefault("clip", (path, n, side)) and
                                   [f"F{i}:{os.path.basename(path)}" for i in range(n)]))

    def request(ep, frames_b64, system, user, s_p, session):
        seen[user] = (frames_b64, system)
        return "a dog", "stop"
    monkeypatch.setattr(backend, "request_caption", request)
    eng = backend.CaptionEngine()
    got = {"captioned": [], "failed": []}
    done = threading.Event()
    eng.captioned.connect(lambda p, c: got["captioned"].append((p, c)), Qt.DirectConnection)
    eng.failed.connect(lambda p, e: got["failed"].append((p, e)), Qt.DirectConnection)
    eng.finished.connect(done.set, Qt.DirectConnection)
    eng.start(paths, [EP], "MAIN SYSTEM", "MAIN USER", s)
    assert done.wait(10)
    for t in eng._threads:
        t.join(5)
    return eng, got, seen


def test_engine_mixed_folder_each_gets_its_own_prompt_and_frames(tmp_path, monkeypatch):
    s = _settings(tmp_path, video_frames=3, video_max_side=600, max_image_side=1024,
                  video_system="VS", video_user="VU {filename}")
    img, clip = str(tmp_path / "dog.png"), str(tmp_path / "run.mp4")
    eng, got, seen = run_mixed(monkeypatch, [img, clip], s)
    assert got["failed"] == []
    assert dict(got["captioned"]) == {img: "[a dog]", clip: "[a dog]"}  # the folder's prefix and suffix on both
    assert seen["FOLDER USER"] == ("IMG:dog.png", "FOLDER SYSTEM for dog")  # one picture, a plain string
    assert seen["VU run"] == (["F0:run.mp4", "F1:run.mp4", "F2:run.mp4"], "VS")  # three frames, the video pair
    assert seen["clip"] == (clip, 3, 600)


def test_engine_clamps_frames_and_uses_the_smaller_side(tmp_path, monkeypatch):
    clip = str(tmp_path / "a.mov")
    _, got, seen = run_mixed(monkeypatch, [clip], _settings(video_frames=20, max_image_side=512, video_max_side=900))
    assert seen["clip"] == (clip, 8, 512) and got["failed"] == []


def test_ffmpeg_missing_fails_the_clip_with_the_hint_and_the_images_are_captioned(tmp_path, monkeypatch):
    monkeypatch.setattr(video, "have_ffmpeg", lambda: False)
    seen = {}
    monkeypatch.setattr(backend, "encode_image", lambda path, side: "IMG")
    monkeypatch.setattr(backend, "request_caption", lambda ep, b, sy, u, s, sess: (seen.setdefault(u, b), ("a dog", "stop"))[1])
    paths = [str(tmp_path / n) for n in ("1.png", "a.mp4", "2.png", "b.webm", "3.png")]
    eng = backend.CaptionEngine()
    got = {"captioned": [], "failed": []}
    done = threading.Event()
    eng.captioned.connect(lambda p, c: got["captioned"].append(p), Qt.DirectConnection)
    eng.failed.connect(lambda p, e: got["failed"].append((p, e)), Qt.DirectConnection)
    eng.finished.connect(done.set, Qt.DirectConnection)
    eng.start(paths, [EP], "", "u", _settings())
    assert done.wait(10)
    assert sorted(got["captioned"]) == sorted(p for p in paths if p.endswith(".png"))
    assert sorted(p for p, _ in got["failed"]) == sorted(p for p in paths if not p.endswith(".png"))
    assert all(e == video.MISSING_MSG for _, e in got["failed"])
    assert "winget install Gyan.FFmpeg" in video.MISSING_MSG


def test_stop_kills_the_running_ffmpeg_and_a_stopped_clip_does_not_fail(tmp_path, monkeypatch):
    killed = []
    monkeypatch.setattr(video, "kill_all", lambda tag=None: killed.append(tag))
    eng = backend.CaptionEngine()
    eng.cancel()
    assert killed == ["frames"]

    clip = str(tmp_path / "a.mp4")

    def frames(path, n, side, cancel=None):
        eng.cancel()  # Stop while the frames are being cut
        raise video.Cancelled()
    _, got, _ = run_mixed(monkeypatch, [clip], _settings(), frames=frames)
    assert got["failed"] == [] and got["captioned"] == []


def test_main_window_closing_kills_every_ffmpeg(win, monkeypatch):
    killed = []
    monkeypatch.setattr(video, "kill_all", lambda tag=None: killed.append(tag))
    win.close()
    assert None in killed


# ------------------------------------------------------------------ listing, sharing a caption file, the role
def test_collect_images_lists_clips_of_all_six_types_in_any_case(tmp_path):
    names = ["a.mp4", "b.MOV", "c.WebM", "d.mkv", "e.AVI", "f.m4v", "g.png", "h.txt", "i.mp4.bak", "j.flv"]
    for n in names:
        (tmp_path / n).write_bytes(b"x")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "k.mp4").write_bytes(b"x")
    flat = sorted(os.path.basename(p) for p in collect_images([str(tmp_path)]))
    assert flat == ["a.mp4", "b.MOV", "c.WebM", "d.mkv", "e.AVI", "f.m4v", "g.png"]
    deep = collect_images([str(tmp_path)], recursive=True)
    assert os.path.join(str(sub), "k.mp4") in deep
    assert collect_images([str(tmp_path / "a.mp4"), str(tmp_path / "h.txt")]) == [str(tmp_path / "a.mp4")]


def test_a_clip_and_an_image_of_one_name_share_a_caption_file(tmp_path):
    clip, img = str(tmp_path / "clip.mp4"), str(tmp_path / "clip.jpg")
    other = str(tmp_path / "other.mp4")
    groups = caption_clashes([clip, img, other])
    assert groups == [[clip, img]] and model_mod.caption_path(clip) == str(tmp_path / "clip.txt")
    assert caption_clashes([clip, str(tmp_path / "clip.MOV")]) == [[clip, str(tmp_path / "clip.MOV")]]


def _wait_adds(w, timeout=10):
    from PySide6.QtWidgets import QApplication
    deadline = time.time() + timeout
    while w.adding and time.time() < deadline:
        QApplication.processEvents()
    assert not w.adding


def _add_to_window(win, tmp_path, names):
    for n in names:
        (tmp_path / n).write_bytes(b"x")
    win._add([str(tmp_path)])
    _wait_adds(win)


def test_window_lists_clips_warns_about_shared_caption_and_counts_them(win, boxes, tmp_path):
    _add_to_window(win, tmp_path, ["clip.mp4", "clip.jpg", "solo.webm"])
    assert sorted(os.path.basename(it["path"]) for it in win.model.items) == ["clip.jpg", "clip.mp4", "solo.webm"]
    assert boxes == ["Files share a caption file"]
    msg = win.statusBar().currentMessage()
    assert "Added 3 file(s)" in msg and "2 of them video clip(s)" in msg


def test_the_grid_role_tells_clips_from_images(win, tmp_path):
    _add_to_window(win, tmp_path, ["a.mp4", "b.png"])
    roles = {os.path.basename(it["path"]): win.model.index(i).data(model_mod.IsVideoRole)
             for i, it in enumerate(win.model.items)}
    assert roles == {"a.mp4": True, "b.png": False}


# ------------------------------------------------------------------ Export dataset
def _clip_file(folder, name, size=100):
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / name
    p.write_bytes(os.urandom(size))
    os.utime(p, (1_600_000_000, 1_600_000_000))
    return str(p)


def test_export_copies_clips_with_their_captions_and_counts_them_as_trainer_types(tmp_path):
    src = tmp_path / "src" / "set"
    clip, img = _clip_file(src, "walk.mp4", 5000), _clip_file(src, "dog.png", 50)
    items = [(clip, "a dog walks", False), (img, "a dog", False)]
    plan = export.build_plan(items)
    assert plan.count == 2 and plan.not_trainer == 0  # the Trainer reads clips: nothing to warn about
    gif = export.build_plan([(_clip_file(src, "x.gif", 10), "g", False)])
    assert gif.not_trainer == 1
    out = export.run_export(plan, tmp_path / "out", "ds", metadata=True)
    assert (out / "set" / "walk.mp4").read_bytes() == open(clip, "rb").read()  # byte for byte
    assert (out / "set" / "walk.txt").read_bytes() == b"a dog walks"
    assert os.stat(out / "set" / "walk.mp4").st_mtime == pytest.approx(1_600_000_000, abs=2)  # the time is kept
    lines = [__import__("json").loads(x) for x in (out / "metadata.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {x["file_name"] for x in lines} == {"set/walk.mp4", "set/dog.png"}
    assert open(clip, "rb").read() == (src / "walk.mp4").read_bytes()  # the original is untouched


def test_export_cancel_in_the_middle_of_a_big_clip_leaves_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(export, "COPY_CHUNK", 64)
    src = tmp_path / "src"
    clip = _clip_file(src, "big.mp4", 64 * 40)
    calls = []

    def stop():
        calls.append(1)
        return len(calls) > 6  # after the size pass and the first pieces of the copy
    with pytest.raises(export.Cancelled):
        export.run_export(export.build_plan([(clip, "a caption", False)]), tmp_path / "out", "ds", cancelled=stop)
    assert os.listdir(tmp_path / "out") == []  # no ds, no ds.rulz-partial
    assert len(calls) > 6
    assert (src / "big.mp4").stat().st_size == 64 * 40


def test_export_copy_is_in_pieces_and_exact(tmp_path, monkeypatch):
    monkeypatch.setattr(export, "COPY_CHUNK", 7)
    src = _clip_file(tmp_path, "a.bin", 100)
    export._copy_file(src, str(tmp_path / "b.bin"), lambda: False)
    assert (tmp_path / "b.bin").read_bytes() == (tmp_path / "a.bin").read_bytes()


# ------------------------------------------------------------------ Compare and vast.ai leave clips out
class _FakeCompare:
    made = []

    def __init__(self, paths, rows, *a, **k):
        self.paths, self.rows, self.title = list(paths), list(rows), "Compare prompts"
        _FakeCompare.made.append(self)

    def deleteLater(self):
        pass

    def windowTitle(self):
        return self.title

    def setWindowTitle(self, t):
        self.title = t

    def exec(self):
        return 0


def _select_rows(win, names):
    from PySide6.QtCore import QItemSelectionModel
    sm = win.grid.selectionModel()
    sm.clearSelection()
    for i, it in enumerate(win.model.items):
        if os.path.basename(it["path"]) in names:
            sm.select(win.proxy.mapFromSource(win.model.index(i)), QItemSelectionModel.Select)


def test_compare_leaves_clips_out_and_says_how_many(win, tmp_path, monkeypatch):
    _add_to_window(win, tmp_path, ["a.mp4", "b.png", "c.mkv", "d.png"])
    win.s["backend"] = "external"
    monkeypatch.setattr(main_window, "CompareDialog", _FakeCompare)
    _FakeCompare.made.clear()
    _select_rows(win, {"a.mp4", "b.png", "c.mkv"})
    win.compare_prompts()
    dlg = _FakeCompare.made[0]
    assert [os.path.basename(p) for p in dlg.paths] == ["b.png"]
    assert "2 clip(s) left out" in dlg.title and "2 clip(s)" in win.statusBar().currentMessage()
    _select_rows(win, {"a.mp4", "c.mkv"})  # only clips: nothing to compare
    _FakeCompare.made.clear()
    win.compare_prompts()
    assert _FakeCompare.made == [] and "images only" in win.statusBar().currentMessage()
    assert "2 clip(s)" in win.statusBar().currentMessage()


def test_vast_dialog_says_clips_are_left_out(win, tmp_path, monkeypatch):
    from captioner import vast_dialog
    _add_to_window(win, tmp_path, ["a.mp4", "b.png", "c.webm"])
    seen = {}

    class FakeVast:
        saved_key = None
        hf_token = type("T", (), {"text": lambda self: ""})()

        def __init__(self, s, n_sel, n_all, parent=None, n_clips=0):
            seen.update(sel=n_sel, all=n_all, clips=n_clips)

        def deleteLater(self):
            pass

        def exec(self):
            return 0
    monkeypatch.setattr(main_window, "VastDialog", FakeVast)
    _select_rows(win, {"a.mp4", "b.png"})
    win.caption_on_vast()
    assert seen == {"sel": 1, "all": 1, "clips": 2}


def test_vast_dialog_shows_the_note(tmp_path):
    from captioner import vast_dialog
    from PySide6.QtWidgets import QLabel
    dlg = vast_dialog.VastDialog(dict(config.DEFAULT_SETTINGS), 1, 2, n_clips=3,
                                 api_factory=lambda key: None, hf_size=lambda *a: None)
    try:
        texts = [lab.text() for lab in dlg.findChildren(QLabel)]
        assert any("vast.ai captions images only" in t and "3" in t for t in texts)
    finally:
        dlg.deleteLater()


def test_vast_run_leaves_clips_out_of_the_upload(monkeypatch):
    from captioner import vast_engine
    kept, skipped = video.split_clips(["1.png", "2.mp4", "3.jpg", "4.mov"])
    assert (kept, skipped) == (["1.png", "3.jpg"], 2)
    assert video.split_clips is vast_engine.video.split_clips  # the engine filters with the same function


# ------------------------------------------------------------------ the preview and Settings
def test_frame_grid_picks_the_largest_arrangement():
    from PySide6.QtCore import QSize
    from captioner.preview_window import frame_grid
    assert frame_grid(1, QSize(800, 600)) == (1, 1)
    assert frame_grid(4, QSize(800, 800)) == (2, 2)
    assert frame_grid(4, QSize(1600, 200)) == (4, 1)
    cols, rows = frame_grid(8, QSize(1000, 600))
    assert cols * rows >= 8


def test_settings_dialog_has_the_video_section_and_saves_it(win):
    from captioner import settings_dialog
    dlg = settings_dialog.SettingsDialog(dict(win.s))
    try:
        assert dlg.vframes.value() == 4 and dlg.vside.value() == 768
        assert dlg.vsystem.toPlainText() == config.VIDEO_SYSTEM and dlg.vuser.toPlainText() == config.VIDEO_USER
        dlg.vframes.setValue(6)
        dlg.vside.setValue(512)
        dlg.vuser.setPlainText("Describe the clip. {filename}")
        out = dlg.result_settings()
        assert (out["video_frames"], out["video_max_side"], out["video_user"]) == (6, 512, "Describe the clip. {filename}")
        assert dlg.vframes.maximum() == 8 and dlg.vframes.minimum() == 1
    finally:
        dlg.deleteLater()


def test_saved_video_settings_of_the_wrong_type_are_ignored():
    s = dict(config.DEFAULT_SETTINGS)
    assert config._fits("x", s["video_frames"]) is False and config._fits(6, s["video_frames"]) is True
    assert config._fits(7, s["video_system"]) is False


@needs_ffmpeg
def test_the_preview_shows_the_frames_the_model_gets(win, tmp_path):
    from PySide6.QtWidgets import QApplication
    from captioner.preview_window import PreviewWindow
    clip = _make_clip(tmp_path / "p.mp4")
    (tmp_path / "z.png").write_bytes(b"")
    win.model.add_paths([clip])
    win.s["video_frames"] = 3
    w = PreviewWindow(win.model, win.proxy, 0, settings=win.current_settings)
    try:
        deadline = time.time() + 20
        while not w.view.frames and time.time() < deadline:
            QApplication.processEvents()
            time.sleep(0.02)
        assert len(w.view.frames) == 3
        assert "3 frame(s)" in w.clip_note.text()
    finally:
        w.close()
        w.deleteLater()


def test_the_preview_says_when_ffmpeg_is_missing(win, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication
    from captioner.preview_window import PreviewWindow
    monkeypatch.setattr(video, "have_ffmpeg", lambda: False)
    clip = str(tmp_path / "p.mp4")
    (tmp_path / "p.mp4").write_bytes(b"x")
    win.model.add_paths([clip])
    w = PreviewWindow(win.model, win.proxy, 0, settings=win.current_settings)
    try:
        deadline = time.time() + 10
        while "ffmpeg" not in w.view.message and time.time() < deadline:
            QApplication.processEvents()
            time.sleep(0.02)
        assert "winget install Gyan.FFmpeg" in w.view.message
    finally:
        w.close()
        w.deleteLater()


# ------------------------------------------------------------------ review fixes (Stop races, close, stale preview)
@pytest.fixture(autouse=True)
def _video_running_again():
    video.restart()
    yield
    video.restart()


def test_a_stop_while_a_process_is_starting_kills_it_and_does_not_poison_the_next_run(monkeypatch):
    kills = []

    class P(FakeProc):
        def kill(self):
            kills.append(self.args[0])
            super().kill()

    def popen_with_stop_in_the_gap(args, **kw):
        video.kill_all("job")  # Stop lands after Popen began but before the process is registered
        return P(lambda p, t: (b'{"streams":[{"duration":"2"}]}' if "ffprobe" in p.args[0] else b"x", b""), args)
    monkeypatch.setattr(video, "have_ffmpeg", lambda: True)
    monkeypatch.setattr(video.shutil, "which", lambda name: name)
    monkeypatch.setattr(video.subprocess, "Popen", popen_with_stop_in_the_gap)
    with pytest.raises(video.Cancelled):
        video.extract_frames("c.mp4", 2, 256, tag="job")
    assert kills == ["ffprobe"] and video._live == {} and video._killed == set()
    # a new run with the same tag starts clean
    FakeFfmpeg(monkeypatch, frames=(b"a", b"b"))
    assert video.extract_frames("c.mp4", 2, 256, tag="job") == [b"a", b"b"]


def test_cancel_is_checked_before_the_probe(monkeypatch):
    ff = FakeFfmpeg(monkeypatch)
    ev = threading.Event()
    ev.set()
    with pytest.raises(video.Cancelled):
        video.extract_frames("c.mp4", 2, 256, cancel=ev)
    assert ff.runs == []


def test_shutdown_stops_waiting_thumbnail_jobs_from_starting_ffmpeg(monkeypatch):
    ff = FakeFfmpeg(monkeypatch, frames=(b"\xff\xd8x",))
    gate_held = video.thumb_gate.acquire(), video.thumb_gate.acquire()
    out = []
    t = threading.Thread(target=lambda: out.append(_catch(lambda: video.middle_frame("c.mp4", 64))))
    t.start()
    time.sleep(0.1)
    video.shutdown()
    for _ in gate_held:
        video.thumb_gate.release()
    t.join(5)
    assert isinstance(out[0], video.Cancelled) and ff.runs == []
    with pytest.raises(video.Cancelled):  # nothing new starts after the shutdown, whatever the tag
        video.extract_frames("c.mp4", 1, 64)
    assert ff.runs == []
    video.restart()
    assert video.middle_frame("c.mp4", 64)


def test_closing_the_window_shuts_video_down_and_clears_queued_thumbnails(win, monkeypatch):
    calls = []
    monkeypatch.setattr(video, "shutdown", lambda: calls.append("shutdown"))
    monkeypatch.setattr(win.model, "drop_queued_thumbs", lambda: calls.append("drop"))
    win.close()
    assert calls == ["shutdown", "drop"] or calls == ["drop", "shutdown"] or set(calls) == {"shutdown", "drop"}


def test_stop_during_the_last_frame_sends_nothing(tmp_path, monkeypatch):
    eng_box = []
    sent = []

    def frames(path, n, side, cancel=None):
        eng_box[0].cancel()  # Stop lands as the last frame is finished
        return ["F0"]
    monkeypatch.setattr(video, "frames_b64", frames)
    monkeypatch.setattr(backend, "request_caption", lambda *a: sent.append(a) or ("x", "stop"))
    eng = backend.CaptionEngine()
    eng_box.append(eng)
    got = {"failed": [], "captioned": [], "started": []}
    eng.failed.connect(lambda p, e: got["failed"].append(p), Qt.DirectConnection)
    eng.captioned.connect(lambda p, c: got["captioned"].append(p), Qt.DirectConnection)
    eng.started.connect(lambda p: got["started"].append(p), Qt.DirectConnection)
    done = threading.Event()
    eng.finished.connect(done.set, Qt.DirectConnection)
    eng.start([str(tmp_path / "a.mp4")], [EP], "", "u", _settings())
    assert done.wait(10)
    assert sent == [] and got == {"failed": [], "captioned": [], "started": []}


def test_an_old_frame_answer_for_the_same_clip_is_ignored(win, tmp_path, monkeypatch):
    from captioner.preview_window import PreviewWindow
    a, b = str(tmp_path / "a.mp4"), str(tmp_path / "b.mp4")
    for p in (a, b):
        (tmp_path / os.path.basename(p)).write_bytes(b"x")
    win.model.add_paths([a, b])
    monkeypatch.setattr(video, "extract_frames", lambda *a, **k: (_ for _ in ()).throw(video.Cancelled()))
    w = PreviewWindow(win.model, win.proxy, 0, settings=win.current_settings)
    try:
        first = w._clip_gen
        w._show(b)
        w._show(a)  # A -> B -> A
        assert w._clip_gen > first + 1
        w._frames_ready(a, [QImage(8, 8, QImage.Format_RGB32)], "", first)  # the first visit's answer
        assert w.view.frames == []
        w._frames_ready(a, [QImage(8, 8, QImage.Format_RGB32)], "", w._clip_gen)
        assert len(w.view.frames) == 1
    finally:
        w.close()
        w.deleteLater()


def test_status_text_counts_clips_and_keeps_the_old_text_without_them(win, tmp_path):
    _add_to_window(win, tmp_path, ["a.png", "b.png"])
    assert win.stats.text().startswith("2 images · 0 captioned · 2 missing")
    for n in ("c.mp4", "d.webm", "e.mkv"):
        (tmp_path / n).write_bytes(b"x")
    win._add([str(tmp_path)])
    _wait_adds(win)
    assert win.stats.text().startswith("5 files (3 clips) · 0 captioned · 5 missing")
