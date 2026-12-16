"""video.py (2.0.0) by itself: what MP4 files say about themselves (and lie about), which frames are looked at, and how
the faces in them become appearances. The helpers here make small videos for the other test_video files too."""
import io
import os
import random
import struct
from datetime import datetime

import cv2
import numpy as np
import pytest

from rulz import imaging, video
from rulz.video import Sampler, Sighting, Tracker

FPS = 2  # few frames: 2 per second still gives every 2-second piece one at its start


# ---- helpers -------------------------------------------------------------------------------------------------------
COLOURS = {"red": (40, 40, 220), "green": (40, 200, 40), "blue": (220, 60, 40), "": (90, 90, 90)}


def picture(*people: str, size=(320, 240)) -> np.ndarray:
    """A frame with a block of colour for each person, side by side (``FakeEngine`` in test_video_scan reads it)."""
    w, h = size
    img = np.full((h, w, 3), 90, np.uint8)
    step = w // 2
    for i, who in enumerate(people):
        img[:, i * step:(i + 1) * step] = COLOURS[who]
    return img


def make_video(path, scenes, fourcc="mp4v", fps=FPS, size=(320, 240)) -> str:
    """``scenes``: (seconds, who is on the left, who is on the right)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    w = cv2.VideoWriter(str(path), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*fourcc), fps, size)
    assert w.isOpened()
    for seconds, *people in scenes:
        frame = picture(*people, size=size)
        for _ in range(round(seconds * fps)):
            w.write(frame)
    w.release()
    return str(path)


def atom(kind: bytes, *parts: bytes) -> bytes:
    body = b"".join(parts)
    return struct.pack(">I", len(body) + 8) + kind + body


def since_1904(dt: datetime) -> int:
    return int(dt.timestamp()) + 2_082_844_800


def mvhd(created=0, scale=1000, duration=4200) -> bytes:
    return atom(b"mvhd", bytes(4), struct.pack(">IIII", created, created, scale, duration), bytes(80))


def apple_meta(values: dict[str, str], full_box=False) -> bytes:
    keys = b"".join(struct.pack(">I", len(k) + 8) + b"mdta" + k.encode() for k in values)
    items = [atom(struct.pack(">I", n), atom(b"data", struct.pack(">II", 1, 0), v.encode()))
             for n, v in enumerate(values.values(), 1)]
    return atom(b"meta", bytes(4) if full_box else b"", atom(b"hdlr", bytes(8), b"mdta", bytes(13)),
                atom(b"keys", bytes(4), struct.pack(">I", len(values)), keys), atom(b"ilst", *items))


def mov(*in_moov: bytes) -> bytes:
    return atom(b"ftyp", b"qt  ", bytes(4)) + atom(b"mdat", bytes(64)) + atom(b"moov", *in_moov)


CREATED, WHERE = "com.apple.quicktime.creationdate", "com.apple.quicktime.location.ISO6709"


def read(tmp_path, data: bytes, name="x.mov") -> video.Mp4Info:
    (tmp_path / name).write_bytes(data)
    return video.read_mp4(str(tmp_path / name))


class FakeCapture:
    """A video that only has the times of its frames. A jump lands ``late`` ms after the time asked for, at the next
    frame of ``keys``, as with the MPEG-TS files of cameras."""

    def __init__(self, times, late=0, damaged=(), fps=0.0, count=0):
        self.times, self.late, self.damaged, self.n = times, late, set(damaged), -1
        self.props = {cv2.CAP_PROP_FPS: fps, cv2.CAP_PROP_FRAME_COUNT: count}
        self.released = False

    def isOpened(self):
        return True

    def grab(self):
        self.n += 1
        return self.n < len(self.times)

    def retrieve(self):
        if self.n in self.damaged:
            raise cv2.error("a damaged frame")
        return True, np.full((24, 32, 3), self.n % 250, np.uint8)

    def set(self, _prop, ms):
        self.n = next((i for i, t in enumerate(self.times) if t is not None and t >= ms + self.late),
                      len(self.times)) - 1

    def get(self, prop):
        if prop == cv2.CAP_PROP_POS_MSEC:
            t = self.times[self.n] if 0 <= self.n < len(self.times) else 0.0
            return float("nan") if t is None else t
        return self.props.get(prop, 0.0)

    def release(self):
        self.released = True


@pytest.fixture
def fake(monkeypatch, tmp_path):
    """``fake(times, ...)``: from now on every video is a FakeCapture like this; returns a path to open."""
    made = []

    def use(times, **kw):
        def open_capture(_path):
            made.append(FakeCapture(times, **kw))
            return made[-1]

        monkeypatch.setattr(video, "open_capture", open_capture)
        (tmp_path / "fake.mkv").write_bytes(bytes(9))
        return str(tmp_path / "fake.mkv")

    use.made = made
    yield use
    assert all(c.released for c in made)


# ---- names and times -----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("ms, text", [(0, "0:00"), (42_999, "0:42"), (750_000, "12:30"), (3_723_000, "1:02:03"),
                                      (None, ""), (-5, "0:00")])
def test_clock(ms, text):
    assert video.clock(ms) == text


def test_a_typescript_module_is_no_video(tmp_path):
    packets = (b"G" + bytes(187)) * 3
    for name, data, yes in (("a.mts", packets, True), ("b.m2ts", (bytes(4) + b"G" + bytes(187)) * 3, True),
                            ("c.mts", b"import { x } from 'y';\n" * 20, False),
                            ("d.mts", b"Genuine text, the same first letter. " * 9, False),
                            ("e.mts", b"", False), ("f.mp4", b"anything", True), ("g.ts", packets, False)):
        (tmp_path / name).write_bytes(data)
        assert video.is_video_file(str(tmp_path / name)) is yes, name


# ---- date, place and length from the file --------------------------------------------------------------------------
def test_the_iphones_own_date_and_place_come_first(tmp_path):
    utc = mvhd(since_1904(datetime(2024, 6, 1, 16, 30)))
    info = read(tmp_path, mov(utc, apple_meta({CREATED: "2024-06-01T18:30:00+0200", WHERE: "+48.8577+002.2950+035/"})))
    # the time of day where it was taken, as photos have it
    assert info.taken_at == imaging.local_timestamp(datetime(2024, 6, 1, 18, 30))
    assert info.position == (48.8577, 2.295) and info.duration_ms == 4200
    again = read(tmp_path, mov(utc, atom(b"udta", apple_meta({CREATED: "2023-01-02T03:04:05Z"}, full_box=True))))
    assert again.taken_at == imaging.local_timestamp(datetime(2023, 1, 2, 3, 4, 5))


def test_the_date_every_camera_writes(tmp_path):
    at = datetime(2021, 7, 4, 18, 30)
    assert read(tmp_path, mov(mvhd(since_1904(at)))).taken_at == at.timestamp()
    long = atom(b"mvhd", b"\1\0\0\0", struct.pack(">QQIQ", since_1904(at), 0, 600, 600 * 7200), bytes(80))
    info = read(tmp_path, mov(long))
    assert info.taken_at == at.timestamp() and info.duration_ms == 7_200_000


@pytest.mark.parametrize("created", [0, 1, 2_082_844_800, 2_082_844_800 + 60, 2 ** 32 - 1])
def test_dates_that_mean_no_date(tmp_path, created):
    info = read(tmp_path, mov(mvhd(created)))
    assert info.duration_ms == 4200
    if created != 2 ** 32 - 1:  # (that one is in 2040: odd, but a date)
        assert info.taken_at is None


@pytest.mark.parametrize("text", ["1904-01-01T00:00:00Z", "1970-01-01T00:00:00Z", "2024-13-45T99:00:00", "soon", ""])
def test_apple_dates_that_mean_no_date(tmp_path, text):
    assert read(tmp_path, mov(mvhd(), apple_meta({CREATED: text or " "}))).taken_at is None


@pytest.mark.parametrize("text, place", [
    ("+27.5916+086.5640+8850/", (27.5916, 86.5640)), ("-33.8568+151.2153/", (-33.8568, 151.2153)),
    ("+4851.46+00217.70/", (48 + 51.46 / 60, 2 + 17.70 / 60)),
    ("-334131.2-0703930.5/", (-(33 + 41 / 60 + 31.2 / 3600), -(70 + 39 / 60 + 30.5 / 3600))),
    ("+00.0000+000.0000/", None), ("+95.0+010.0/", None), ("+10.0+190.0/", None), ("nowhere", None),
])
def test_positions(tmp_path, text, place):
    raw = text.encode()
    for part in (apple_meta({WHERE: text}), atom(b"udta", atom(b"\xa9xyz", struct.pack(">HH", len(raw), 0x15c7), raw),
                                                 bytes(4))):
        assert read(tmp_path, mov(mvhd(), part)).position == (pytest.approx(place) if place else None)


def test_lengths_that_are_not_known(tmp_path):
    assert read(tmp_path, mov(mvhd(duration=0))).duration_ms is None
    assert read(tmp_path, mov(mvhd(duration=2 ** 32 - 1))).duration_ms is None
    assert read(tmp_path, mov(mvhd(scale=0))).duration_ms is None
    in_pieces = atom(b"mvex", atom(b"mehd", bytes(4), struct.pack(">I", 9000)))
    assert read(tmp_path, mov(mvhd(duration=0), in_pieces)).duration_ms == 9000


GOOD = mov(mvhd(since_1904(datetime(2021, 7, 4))), apple_meta({CREATED: "2024-06-01T18:30:00Z", WHERE: "+10.0+020.0/"}),
           atom(b"udta", atom(b"\xa9xyz", struct.pack(">HH", 11, 0), b"+10.0+020.0/")))


@pytest.mark.parametrize("data", [
    b"", b"moov", struct.pack(">I", 0xFFFFFFFF) + b"moov",
    struct.pack(">I", 1) + b"moov" + struct.pack(">Q", 2 ** 64 - 1),
    struct.pack(">I", 1) + b"moov" + struct.pack(">Q", 0),
    struct.pack(">I", 7) + b"moov" + bytes(50),                                          # shorter than its own head
    mov(struct.pack(">I", 2 ** 31) + b"mvhd" + bytes(100)),                              # longer than what holds it
    mov(struct.pack(">I", 12) + b"mvhd" + bytes(4)),
    mov(apple_meta({}).replace(struct.pack(">II", 0, 0), struct.pack(">II", 0, 2 ** 32 - 1), 1)),
], ids=range(9))
def test_impossible_sizes_mean_nothing_is_known(tmp_path, data):
    assert read(tmp_path, data) == video.Mp4Info()


def test_a_file_cut_off_or_changed_anywhere_is_never_an_error(tmp_path):
    good = video.read_mp4(str(_write(tmp_path / "good.mov", GOOD)))
    assert good.taken_at and good.position
    rng = random.Random(1)
    for n in list(range(len(GOOD))) * 5:
        video._parse(io.BytesIO(GOOD[:n]), n)
        bad = bytearray(GOOD)
        for _ in range(rng.randint(1, 4)):
            bad[rng.randrange(len(bad))] = rng.choice((0, 1, 8, 0x7F, 0x80, 0xFF))
        info = video._parse(io.BytesIO(bytes(bad)), len(bad))
        assert info.duration_ms is None or 0 < info.duration_ms <= video.MAX_MS
        assert info.position is None or (abs(info.position[0]) <= 90 and abs(info.position[1]) <= 180)


def _write(path, data):
    path.write_bytes(data)
    return path


class _Counting(io.BytesIO):
    reads = got = 0

    def read(self, n=-1):
        self.reads += 1
        data = super().read(n)
        self.got += len(data)
        return data


@pytest.mark.parametrize("data", [
    atom(b"free") * 100_000,                                                # many, many small ones
    mov(atom(b"udta", atom(b"\xa9abc") * 100_000)),
    mov(atom(b"meta", atom(b"hdlr", bytes(25)), atom(b"keys", bytes(4), struct.pack(">I", 10 ** 9),
                                                     (struct.pack(">I", 8) + b"mdta") * 100_000))),
], ids=["top", "udta", "keys"])
def test_a_file_made_to_take_long_is_given_up(data):
    f = _Counting(data)
    video._parse(f, len(data))
    assert f.reads < 10_000 and f.got <= 1 << 20


def test_other_formats_and_unreadable_files(tmp_path):
    assert read(tmp_path, GOOD, "x.avi") == video.Mp4Info()
    with pytest.raises(OSError):
        video.read_mp4(str(tmp_path / "gone.mp4"))
    assert video.read_taken_at(str(tmp_path / "gone.mp4")) is None


# ---- which frames --------------------------------------------------------------------------------------------------
UNEVEN = [0, 33, 1400, 1990, 2500, 2533, 2566, 7100, 7101, 7101, 9999, 10_000, 14_500, 21_000, 21_040, 30_000, 33_100,
          39_000, 41_000, 55_000, 55_500, 58_200, 71_000, 72_000, 72_900, 75_000]


def test_one_frame_of_each_two_seconds_by_its_true_time(fake):
    path = fake(UNEVEN)
    s = Sampler(path, 2000)
    got = [ms for ms, _ in s]
    assert got == [0, 2500, 7100, 9999, 10_000, 14_500, 21_000, 30_000, 33_100, 39_000, 41_000, 55_000, 58_200, 71_000,
                   72_000, 75_000]
    assert s.last_ms == 75_000


@pytest.mark.parametrize("late", [0, 800, 3000, 9000, 50_000])
def test_going_on_gives_exactly_the_frames_that_were_left(fake, late):
    """Wherever the jump lands: also seconds after the place it was asked for, or past the end."""
    path = fake(UNEVEN, late=late, damaged={4, 12})
    whole = [(ms, int(img[0, 0, 0])) for ms, img in Sampler(path, 2000)]
    assert 2500 not in dict(whole) and 2533 in dict(whole)  # the next good frame stands in for a damaged one
    for n, (ms, _) in enumerate(whole):
        assert [(t, int(img[0, 0, 0])) for t, img in Sampler(path, 2000, after_ms=ms)] == whole[n + 1:]


def test_frames_without_a_time_are_passed_over(fake):
    assert [ms for ms, _ in video.sample(fake([0, None, 2100, 1e15, -40, 4100]), 2000)] == [0, 2100, 4100]
    assert [ms for ms, _ in video.sample(fake([None, None]), 2000)] == []
    assert [ms for ms, _ in video.sample(fake([]), 2000)] == []


def test_stop_is_looked_at_for_every_frame(fake):
    asked = []
    frames = video.sample(fake(list(range(0, 100_000, 40))), 50_000, lambda: asked.append(1) or len(asked) > 7)
    with pytest.raises(video.Stopped):
        list(frames)
    assert len(asked) == 8


def test_frame_at_is_the_frame_there_or_the_last_one(fake):
    for late in (0, 3000, 50_000):
        path = fake(UNEVEN, late=late)
        for ms, n in ((0, 0), (1, 1), (21_000, 13), (21_001, 14), (74_000, 25), (75_000, 25), (10 ** 7, 25)):
            assert np.asarray(video.frame_at(path, ms))[0, 0, 0] == n, (late, ms)
    assert video.frame_at(str(fake([0])) + ".gone", 0) is None


def test_a_real_file(tmp_path):
    folder = tmp_path / "ünïcødé 日本" / ("long " * 20).strip() / ("name " * 20).strip()
    path = make_video(folder / "größe.mp4", [(3, "red"), (3, "", "green"), (1, "blue")])
    about = video.info(path)
    assert (about.duration_ms, about.width, about.height, about.position) == (7000, 320, 240, None)
    frames = list(video.sample(path, 2000))
    assert [ms for ms, _ in frames] == [0, 2000, 4000, 6000]
    r, g, b = np.asarray(video.frame_at(path, 4000))[120, 240]
    assert g > 150 and r < 90 and b < 90
    assert video.frame_at(path, 4000, 160).size == (160, 120)


@pytest.mark.parametrize("name, fourcc", [("a.avi", "MJPG"), ("a.mkv", "mp4v"), ("a.mov", "mp4v")])
def test_other_containers(tmp_path, name, fourcc):
    path = make_video(tmp_path / name, [(9, "red")], fourcc)
    whole = [ms for ms, _ in video.sample(path, 2000)]
    assert whole == [0, 2000, 4000, 6000, 8000]
    assert [ms for ms, _ in video.sample(path, 2000, after_ms=4000)] == [6000, 8000]
    assert video.info(path).duration_ms == 9000


def test_a_video_held_upright(tmp_path):
    """Phones write the picture lying on its side and say how to turn it."""
    path = tmp_path / "up.mp4"
    make_video(path, [(3, "red", "green")])
    data = bytearray(path.read_bytes())
    at = data.index(b"tkhd") + 4 + 40
    data[at:at + 36] = struct.pack(">9i", 0, 1 << 16, 0, -(1 << 16), 0, 0, 240 << 16, 0, 1 << 30)
    path.write_bytes(data)
    about, shown = video.look(str(path))
    assert (about.width, about.height) == (240, 320) == shown.size
    _, frame = next(iter(video.sample(str(path), 2000)))
    assert frame.shape == (320, 240, 3)
    top, bottom = frame[40, 120], frame[280, 120]
    assert top[2] > 150 > bottom[2] and bottom[1] > 150 > top[1]  # red was on the left: it is at the top now


def test_the_picture_shown_is_not_a_black_one(tmp_path):
    black = np.zeros((240, 320, 3), np.uint8)
    path = str(tmp_path / "dark.mp4")
    w = cv2.VideoWriter(path, cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (320, 240))
    for n in range(80):
        w.write(black if n < 30 else picture("red", "green"))
    w.release()
    assert np.asarray(video.look(path)[1]).mean() > 50
    # black all the way: shown as it is
    path = make_video(tmp_path / "black.mp4", [(2, "", "")])
    assert video.look(path)[1].size == (320, 240)


def test_without_a_length_the_first_seconds_are_looked_at(fake):
    path = fake(list(range(0, 60_000, 40)))
    about, shown = video.look(path)
    assert about.duration_ms is None and (about.width, about.height) == (32, 24) == shown.size


def test_no_video_at_all(tmp_path):
    (tmp_path / "text.mp4").write_bytes(b"not a video" * 50)
    (tmp_path / "empty.mov").write_bytes(b"")
    (tmp_path / "head.mp4").write_bytes(GOOD)
    for name in ("text.mp4", "empty.mov", "head.mp4"):
        with pytest.raises(video.NotAVideo):
            video.look(str(tmp_path / name))
        assert video.frame_at(str(tmp_path / name), 0) is None
    with pytest.raises(OSError):
        video.look(str(tmp_path / "gone.mp4"))


def test_a_video_without_frames(fake):
    with pytest.raises(video.NotAVideo):
        video.look(fake([]))


# ---- appearances ---------------------------------------------------------------------------------------------------
def vec(*parts) -> np.ndarray:
    v = np.zeros(128, np.float32)
    v[:len(parts)] = parts
    return v / np.linalg.norm(v)


def face(ms, v, px=100.0, sharp=0.1, score=0.9, x=0.1, **kw) -> Sighting:
    return Sighting(ms, (x, 0.1, 0.2, 0.3), score, v, px, sharp, b"jpeg%d" % ms, **kw)


A, B = vec(1), vec(0, 1)


def spans(tracker):
    return [(a.from_ms, a.to_ms, a.best.ms) for a in tracker.finish()]


def test_one_stay_is_one_appearance_with_its_best_face():
    t = Tracker(0.36)
    for ms, px, sharp, yaw in ((0, 60, .1, 0), (2000, 90, .1, 0), (4000, 200, .002, 0), (6000, 95, .1, 0.9)):
        t.add(ms, [face(ms, A, px, sharp, yaw=yaw)])
    t.add(8000, [])
    assert spans(t) == [(0, 6000, 2000)]  # not the bigger but blurred one, nor the one looking away


def test_away_for_more_than_ten_seconds_is_a_new_appearance():
    t = Tracker(0.36)
    for ms in (0, 2000, 12_000, 24_001, 26_000):
        t.add(ms, [face(ms, A)])
    assert [s[:2] for s in spans(t)] == [(0, 12_000), (24_001, 26_000)]


def test_two_people_in_one_frame_stay_two():
    t = Tracker(0.36)
    alike = vec(1, 0.8)  # looks like A, but is in the frame with A
    for ms in (0, 2000):
        t.add(ms, [face(ms, alike, x=0.6), face(ms, A, x=0.1)])
    out = t.finish()
    assert len(out) == 2 and {a.looks for a in out} == {2}
    assert {float(a.best.embedding @ A) > 0.99 for a in out} == {True, False}


def test_joining_takes_more_than_a_match():
    near = vec(1, 2.4)  # 0.385 alike: a match (0.36), but not 0.05 more than one
    assert 0.36 < float(near @ A) < 0.41
    t = Tracker(0.36)
    for ms, v in ((0, A), (2000, near), (4000, A), (6000, near)):
        t.add(ms, [face(ms, v)])
    assert [s[:2] for s in spans(t)] == [(0, 4000), (2000, 6000)]


def test_seen_once_only_counts_when_big_and_sharp():
    for px, sharp, kept in ((64, 0.02, True), (63, 0.02, False), (200, 0.01, False)):
        t = Tracker(0.36)
        t.add(0, [face(0, A, px, sharp)])
        assert bool(t.finish()) is kept


def test_sharpness_tells_a_blurred_face():
    rng = np.random.default_rng(0)
    sharp = cv2.resize(rng.integers(0, 255, (8, 8, 3), np.uint8), (96, 96), interpolation=cv2.INTER_NEAREST)
    soft = cv2.GaussianBlur(sharp, (0, 0), 6)
    box = (0, 0, 1, 1)
    assert video.sharpness(sharp, box) > 0.06 > video.ONE_LOOK_SHARP > video.sharpness(soft, box)
    assert video.sharpness((sharp * 0.3).astype(np.uint8), box) > 0.06  # in the dark it is as sharp
    assert video.sharpness(sharp, (0.5, 0.5, 0, 0)) >= 0 and video.sharpness(sharp, (2, 2, 1, 1)) == 0


def test_a_saved_tracker_goes_on_exactly_as_it_was():
    rng = np.random.default_rng(3)
    frames = []
    for n in range(60):
        people = [vec(*(np.eye(6)[k] + rng.normal(0, 0.2, 6))) for k in range(6) if rng.random() < 0.4]
        frames.append((n * 2000, [face(n * 2000, v, float(rng.uniform(40, 200)), float(rng.uniform(0, 0.1)),
                                       expression="happy", expr_conf=float(rng.random()), yaw=float(rng.normal()),
                                       pose="sitting", arms_up=bool(rng.random() < .5)) for v in people]))
    whole, parts = Tracker(0.36), Tracker(0.36)
    for ms, faces in frames:
        whole.add(ms, faces)
        parts.add(ms, faces)
        parts = Tracker.load(parts.dump())
    assert len(whole.finish()) > 10
    assert whole.dump() == parts.dump()


def test_a_list_of_videos_is_not_followed(tmp_path):
    """FFmpeg goes by what is in a file, not by its name."""
    make_video(tmp_path / "real.mp4", [(3, "red")])
    (tmp_path / "list.mp4").write_text("ffconcat version 1.0\nfile 'real.mp4'\n")
    with pytest.raises(video.NotAVideo):
        video.look(str(tmp_path / "list.mp4"))


@pytest.mark.parametrize("text", ["", "null", "[]", "{}", '{"v":0,"threshold":0.3,"open":[],"done":[]}',
                                  '{"v":1,"threshold":0.3,"open":[[1,2]],"done":[]}',
                                  '{"v":1,"threshold":"x","open":[],"done":[]}', '{"v":1,"threshold":0.3,"open":[]'])
def test_a_damaged_save_is_not_used(text):
    assert Tracker.load(text) is None
    t = Tracker(0.36)
    t.add(0, [face(0, A)])
    good = t.dump()
    assert Tracker.load(good) is not None
    assert Tracker.load(good.replace('"open":[[0', '"open":[["0x"')) is None


def test_cuts_never_open_a_gpu(monkeypatch):
    """The decoder is asked for FFmpeg on the processor, each time."""
    asked = []
    monkeypatch.setattr(cv2, "VideoCapture", lambda *a: asked.append(a) or FakeCapture([0]))
    video.open_capture("x.mp4")
    assert asked == [("x.mp4", cv2.CAP_FFMPEG, [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE])]
    assert os.path.splitext("x.mp4")[1] in video.VIDEO_EXTS and ".ts" not in video.VIDEO_EXTS
