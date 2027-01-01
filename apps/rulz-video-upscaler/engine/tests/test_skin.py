"""Real skin. The rules around it run everywhere; following and laying need torch and scipy, which come with WanGP, so those
tests are left out where they are missing. real_wangp.py runs skin_checks.py on Windows with WanGP's own packages."""
import json
import subprocess
import weakref
from types import SimpleNamespace

import numpy as np
import pytest

import skin_checks
from pictures import face, frames, number_of
from skin_checks import face_video, raw
from test_job import bench, numbers  # noqa: F401  (a fixture)
from upscaler import media, skin
from upscaler.errors import UserError
from upscaler.job import read_spec


# ---- reading ----

def test_pictures_come_with_the_numbers_of_the_file(video, tmp_path):
    source = video((12, 8), name="numbers.mp4")
    clip = media.probe(source)
    whole = raw(source)
    assert np.array_equal(np.stack(list(media.yuv_frames(clip, 0, 20))), whole)
    assert np.array_equal(np.stack(list(media.yuv_frames(clip, 7, 5))), whole[7:12])
    beyond = list(media.yuv_frames(clip, 18, 5))  # the last one stays
    assert len(beyond) == 5 and all(np.array_equal(picture, whole[19]) for picture in beyond[1:])
    with pytest.raises(UserError, match="Could not read"):
        list(media.yuv_frames(clip, 40, 2))


@pytest.mark.parametrize("fps, name", [(24, "a.mp4"), (30000 / 1001, "b.mp4"), (25, "c.ts"), (60, "d.mkv"), (24, "e.avi"), (30000 / 1001, "f.avi")])
def test_a_start_inside_the_video_finds_its_frame(video, fps, name):
    clip = media.probe(video((40,), name=name, fps=fps))
    for start in range(39) if name.endswith("avi") else (0, 1, 13, 38):
        assert [number_of(frame) for frame in media.small_frames(clip, 160, 90, start, 2)] == [start, start + 1]


def test_small_pictures_have_the_right_colours(tmp_path):
    """BT.709 numbers read as BT.709."""
    file, colour = str(tmp_path / "red.mp4"), (200, 40, 60)
    worked, said = media.run(["-f", "lavfi", "-i", "color=c=0x%02x%02x%02x:s=320x180:r=24:d=0.5" % colour, "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
                              "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-c:v", "libx264", "-crf", "4", file])
    assert worked, said
    clip = media.probe(file)
    seen = next(iter(media.small_frames(clip, 80, 44, 0, 1))).reshape(-1, 3).mean(0)
    assert clip.tags[0] == 1 and np.abs(seen - colour).max() < 7
    wrong = next(iter(media.small_frames(clip, 80, 44, 0, 1, (6, 6, 6)))).reshape(-1, 3).mean(0)
    assert np.abs(wrong - colour).max() > 12


# ---- settings ----

def test_settings_are_checked():
    assert skin.read({}) == skin.START
    asked = skin.read({"who": "man-64", "strength": 9, "sharp": -1, "seed": 10 ** 9, "pores": "0.5"})
    assert (asked["who"], asked["strength"], asked["sharp"], asked["seed"], asked["pores"]) == ("man-64", 2, 0, skin.MOST_SEED, .5)
    for wrong in (None, [], {"who": "someone"}, {"strength": "a lot"}, {"strength": float("nan")}, {"seed": None}, {"who": ["man-64"]}):
        with pytest.raises(UserError):
            skin.read(wrong)


def test_every_slider_moves_only_its_own_thing():
    start = skin.mix_of(skin.START)
    changed = lambda **facts: {key for key, value in skin.mix_of({**skin.START, **facts}).items() if value != start[key]}
    assert changed(sharp=1) == {"sharp"} and changed(lines=1) == {"lines"} and changed(freckles=1) == {"freckles"} and changed(seed=4) == {"seed"}
    assert changed(pores=2) == {"size"} and changed(shine=2) == {"shine", "oil"} and changed(strength=1) == {"bumps", "pores", "colour", "seen"}
    nothing = {**skin.START, "sharp": 0, "strength": 0}
    assert skin.mix_of(nothing) is None and skin.mix_of({**nothing, "lines": .1}) and skin.mix_of({**nothing, "shine": 1.5})


def test_every_skin_is_there_with_its_credit():
    folder = skin.Path(skin.__file__).parent / "face" / "skins"
    assert sorted(path.name for path in folder.iterdir() if path.is_dir()) == sorted(skin.PEOPLE)
    for who in skin.PEOPLE:
        assert {path.name for path in (folder / who).iterdir()} == {"ranges.json", *(f"{part}.webp" for part in ("h", "pit", "brown", "red", "shine", "rough"))}
        assert (folder / who / "h.webp").read_bytes()[:4] == b"RIFF"  # not turned into text by git
    credit = (folder / "CREDITS.md").read_text(encoding="utf-8")
    assert "HSRD-100" in credit and "CC BY 4.0" in credit and all(who in credit for who in skin.PEOPLE)


def test_which_jobs_get_it():
    def of(**facts):
        return read_spec({"source": __file__, "mode": "upscale", "speed": "fast", "size": "fullhd", "how": "one", "output": str(skin.Path(__file__).parent), **facts})["skin"]
    assert of() is None and of(skin=None) is None and of(mode="hdr", skin={}) is None
    assert of(skin={}) == skin.START and of(mode="objects", skin={"who": "man-24"})["who"] == "man-24"
    zero = {"sharp": 0, "strength": 0}
    assert of(skin=zero) is None  # a render without it
    with pytest.raises(UserError, match="Every slider"):
        of(mode="skin", skin=zero)


# ---- jobs, with stand-ins for following and laying ----

@pytest.fixture
def laid(bench, monkeypatch):  # noqa: F811
    seen = SimpleNamespace(followed=[], laid=[], faces=1)

    def follow_shot(clip, start, end, tags, folder, say=None, stopped=lambda: False):
        seen.followed.append((clip.width, start, end, tags, folder.name))
        say(1.0)
        return [SimpleNamespace(start=0, n=end - start)] * seen.faces

    def lay_on(clip, target, tags, mix, tracks, start, count, say=None, check=None):
        seen.laid.append((mix, [(first, end) for first, end, _ in tracks], start, count))
        with media.Writer(target, clip.width, clip.height, clip.fps, yuv=True) as writer:
            for picture in media.yuv_frames(clip, start, count):
                check()
                writer.write(picture)
                say(writer.count)
        return target
    monkeypatch.setattr(skin, "version", lambda: 1)
    monkeypatch.setattr(skin, "follow_shot", follow_shot)
    monkeypatch.setattr(skin, "lay_on", lay_on)
    monkeypatch.setattr(skin, "on_picture", lambda picture, how: (picture, seen.faces))
    return seen


def note_in(file):
    return subprocess.run([media.ffmpeg(), "-i", file], capture_output=True, text=True, errors="replace").stderr


def test_only_the_skin(bench, laid, video):  # noqa: F811
    source = video((30, 20, 20), fps=30)
    end = bench.run(source, mode="skin", skin={"who": "man-50"}, cuts=[0, 30, 50], skipped=[30])
    assert end["state"] == "done", end["error"]
    result = end["result"]
    made = media.probe(result["files"][0])
    assert result["files"] == [str(bench.output / "clip_skin.mp4")] and result["skin"] and result["before"] == source
    assert made.audio and (made.width, made.height) == (320, 180) and numbers(made.path) == list(range(70)) and not bench.model.jobs
    assert [entry[1:3] for entry in laid.followed] == [(0, 30), (50, 70)] and laid.laid[0][1:] == ([(0, 30), (50, 70)], 0, 70)
    assert laid.laid[0][0]["skin"] == "man-50" and "HSRD-100" in note_in(made.path) and "Upscaled with AI" not in note_in(made.path)
    progress = [event["progress"] for event in bench.events]
    assert progress == sorted(progress)


def test_only_the_skin_as_files(bench, laid, video):  # noqa: F811
    source = video((30, 20, 20), fps=30)
    result = bench.done(source, mode="skin", skin={}, cuts=[0, 30, 50], skipped=[0], how="apart")
    assert [skin.os.path.basename(file) for file in result["files"]] == ["clip_skin_shot02.mp4", "clip_skin_shot03.mp4"]
    assert numbers(result["files"][0]) == list(range(30, 50)) and numbers(result["files"][1]) == list(range(50, 70))
    assert numbers(result["before"]) == list(range(30, 50)) and media.probe(result["files"][1]).audio


def test_a_video_that_has_to_be_counted_is_read_once(bench, laid, video, monkeypatch):  # noqa: F811
    source = video((30, 20, 20), fps=24, name="clip.avi")
    starts, usual = [], media._some
    monkeypatch.setattr(media, "_some", lambda clip, start, *args: starts.append((skin.os.path.basename(clip.path)[-9:], start)) or usual(clip, start, *args))
    result = bench.done(source, mode="skin", skin={}, cuts=[0, 30, 50], how="apart")
    assert numbers(result["files"][1]) == list(range(30, 50)) and numbers(result["files"][2]) == list(range(50, 70))
    assert [start for name, start in starts if name != "quick.mp4"] == [0]
    progress = [event["progress"] for event in bench.events]
    assert progress == sorted(progress)
    bench.done(source, mode="skin", skin={}, cuts=[0, 30, 50])
    assert numbers(bench.last["result"]["files"][0]) == list(range(70))


def test_the_followed_shots_of_a_job_all_stay(tmp_path):
    for number in range(100):
        (tmp_path / str(number)).mkdir()
        skin.os.utime(tmp_path / str(number), (number, number))
    skin.tidy(tmp_path, [str(number) for number in range(45)])
    left = sorted(int(path.name) for path in tmp_path.iterdir())
    assert left == [*range(45), *range(60, 100)]


def test_after_an_upscale(bench, laid, video):  # noqa: F811
    source = video((30, 20), fps=24)
    result = bench.done(source, skin={}, cuts=[0, 30], skipped=[30])
    made = media.probe(result["files"][0])
    assert skin.os.path.basename(made.path) == "clip_fullhd_skin.mp4" and result["skin"] and numbers(made.path) == list(range(50))
    assert [entry[:3] for entry in laid.followed] == [(480, 0, 30)]  # in the finished picture, and only the shots that count
    assert "Upscaled with AI" in note_in(made.path) and "HSRD-100" in note_in(made.path)
    first = laid.followed[0][4]
    bench.done(source, skin={"who": "man-24", "freckles": 1}, cuts=[0, 30], skipped=[30])
    assert laid.followed[1][4] == first  # another skin follows nothing again
    bench.done(source, skin={}, speed="full", cuts=[0, 30], skipped=[30])
    assert laid.followed[2][4] != first  # another picture does


def test_after_an_upscale_as_files(bench, laid, video):  # noqa: F811
    result = bench.done(video((30, 20)), skin={}, cuts=[0, 30], how="apart")
    assert [skin.os.path.basename(file) for file in result["files"]] == ["clip_fullhd_skin_shot01.mp4", "clip_fullhd_skin_shot02.mp4"]
    assert numbers(result["files"][1]) == list(range(30, 50)) and [entry[1:3] for entry in laid.followed] == [(0, 30), (0, 20)]


def test_without_a_face(bench, laid, video, tmp_path):  # noqa: F811
    laid.faces = 0
    source = video((30,))
    end = bench.run(source, mode="skin", skin={})
    assert end["state"] == "error" and end["error"] == skin.NO_FACE and not laid.laid
    result = bench.done(source, skin={})
    assert result["note"] == skin.NO_FACE and not result["skin"] and "HSRD-100" not in note_in(result["files"][0])
    picture = media.save_image(frames(source)[3], tmp_path / "p.png")
    assert bench.run(picture, mode="skin", skin={})["error"] == skin.NO_FACE


def test_a_picture(bench, laid, video, tmp_path):  # noqa: F811
    picture = media.save_image(frames(video((30,)))[9], tmp_path / "p.png")
    result = bench.done(picture, mode="skin", skin={})
    assert skin.os.path.basename(result["files"][0]) == "p_skin.png" and (result["width"], result["height"], result["skin"]) == (320, 180, True)
    assert not bench.model.jobs and np.array_equal(media.read_image(result["files"][0]), media.read_image(picture))
    assert skin.COMMENT.encode() in skin.Path(result["files"][0]).read_bytes()


def test_stopping(bench, laid, video, monkeypatch):  # noqa: F811
    monkeypatch.setattr(skin, "follow_shot", lambda clip, start, end, tags, folder, say, stopped: job.stop() and None)
    job = bench.job(video((30,)), mode="skin", skin={})
    job.run()
    assert bench.last["state"] == "stopped" and not list(bench.output.glob("*.mp4"))


def test_hdr_is_told_what_to_do(bench, laid, video, monkeypatch):  # noqa: F811
    source, probe = video((30,)), media.probe
    monkeypatch.setattr(media, "probe", lambda path: skin.media.dataclasses.replace(probe(path), hdr=True))
    end = bench.run(source, mode="skin", skin={})
    assert end["state"] == "error" and "Choose Upscale" in end["error"]


# ---- the real thing ----

@pytest.fixture
def real():
    pytest.importorskip("torch")
    pytest.importorskip("scipy")


FULL = skin.read({"strength": 1, "freckles": 1})


@pytest.mark.parametrize("check", [skin_checks.only_on_the_face, skin_checks.on_a_picture, skin_checks.small_faces_in_large_pictures, skin_checks.a_box_goes_with_a_face])
def test_it_is_only_on_the_face(real, tmp_path, check):
    check(tmp_path)


def test_the_faces_of_a_picture(tmp_path):
    pytest.importorskip("scipy")  # no torch: only the two small networks look at it
    skin_checks.every_face_of_a_picture_is_named(tmp_path)


def test_a_long_shot_is_followed_in_pieces(real, tmp_path, monkeypatch):
    from upscaler.skin import follow
    monkeypatch.setattr(follow, "PIECE", 36)
    monkeypatch.setattr(follow, "OVER", 8)
    clip = media.probe(face_video(tmp_path / "face.mp4", count=70))
    followed, usual, joined, before = {}, follow._follow_piece, follow._joined, []
    monkeypatch.setattr(follow, "_follow_piece", lambda *args: followed.setdefault(args[3], usual(*args)))
    apart = lambda: np.mean([np.linalg.norm(followed[28].x(index) - followed[0].x(28 + index), axis=2)[follow.IN].mean() for index in range(8)])
    monkeypatch.setattr(follow, "_joined", lambda *args: before.append(apart()) or joined(*args))
    track, = skin.follow_shot(clip, 0, 70, clip.tags, None)
    assert track.n == 70 and sorted(followed) == [0, 28]
    assert apart() < before[0] / 4  # where they share pictures, the second lies on the first. 5.4 and 0.4 dots on a real face


def test_a_shot_is_only_in_memory_while_it_is_worked_on(real, tmp_path, monkeypatch):
    clip = media.probe(face_video(tmp_path / "face.mp4", count=60))
    kept = [(start, start + 20, *skin.follow_shot(clip, start, start + 20, clip.tags, tmp_path / "kept" / str(start))) for start in (0, 20, 40)]
    loaded, load = [], skin.Kept.load
    monkeypatch.setattr(skin.Kept, "load", lambda self: loaded.append(weakref.ref(track := load(self))) or track)
    alive = []
    skin.lay_on(clip, str(tmp_path / "made.mp4"), clip.tags, skin.mix_of(FULL), kept, 0, 60,
                lambda done: alive.append(sum(one() is not None for one in loaded)))
    assert len(loaded) == 3 and max(alive) <= 2 and media.probe(str(tmp_path / "made.mp4")).frames == 60


def test_the_look_at_a_picture(real, tmp_path, work):
    picture = face(960, 720, (480, 350), 1.5)
    file = media.save_image(picture, tmp_path / "face.png")
    seen = work.skin(file, 0, (0, 1), FULL, 1920, None)
    before, after = media.read_image(seen["before"]), media.read_image(seen["after"])
    assert before.shape == after.shape == (seen["height"], seen["width"], 3) and np.abs(before.astype(int) - after).mean() > 0.2
    assert seen["faces"][0]["x"] == pytest.approx(0.5, abs=0.02) and seen["faces"][0]["y"] == pytest.approx(0.49, abs=0.06)
    other = work.skin(file, 0, (0, 1), skin.read({"who": "man-64"}), 1920, [0.5, 0.5])
    assert other["before"] == seen["before"] and other["after"] != seen["after"]
    json.dumps(other)


def test_the_look_at_a_video(real, tmp_path, work):
    source = face_video(tmp_path / "face.mp4", count=20)
    seen = work.skin(source, 19, (0, 20), FULL, 640, None)
    assert seen["frame"] == 19 and seen["faces"][0]["x"] == pytest.approx((300 + 19) / 640, abs=0.02)
    empty = media.save_image(np.full((480, 640, 3), 90, np.uint8), tmp_path / "empty.png")
    with pytest.raises(UserError, match="No face"):
        work.skin(empty, 0, (0, 1), FULL, 640, None)


def test_the_look_goes_by_the_size_of_the_result(real, tmp_path, work):
    source = media.save_image(face(320, 240, (160, 118), 0.25), tmp_path / "small.png")
    with pytest.raises(UserError, match="No face"):
        work.skin(source, 0, (0, 1), FULL, 320, None)
    assert len(work.skin(source, 0, (0, 1), FULL, 1280, None)["faces"]) == 1  # four times larger after the render
    large = media.save_image(face(1920, 1080, (960, 540), 0.5), tmp_path / "large.png")
    assert len(work.skin(large, 0, (0, 1), FULL, 1920, None)["faces"]) == 1
    with pytest.raises(UserError, match="No face"):  # too small in a result of half the size
        work.skin(large, 0, (0, 1), FULL, 960, None)


def test_a_large_face_is_found_beside_many_small_ones(real):
    from upscaler.skin import follow

    def crowd(size, large):
        picture = np.concatenate([np.concatenate([face(240, 270, (120, 135), size)] * 8, 1)] * 2)
        return np.concatenate([picture, face(1920, 540, (960, 260), 1.2 if large else 0.01)])[..., ::-1]
    for size in (0.27, 0.4):  # too small to count, and just large enough: more than there are places
        shown = [crowd(size, False)] * 6 + [crowd(size, True)] * 12
        tracks = skin._faces_in(shown)
        assert len(tracks) <= follow.MAX_FACES + 2 and max(np.ptp(skin.spot(track, 0)[[1, 3]]) for track in tracks) > 250


@pytest.mark.parametrize("name", ["a.ts", "b.avi", "c.mp4"])
def test_a_few_pictures_far_inside(video, work, name):
    clip, _ = work.clip(video((240,), name=name, fps=24))
    assert [number_of(np.ascontiguousarray(picture[..., ::-1])) for picture in media.few_frames(clip, 201, 9)] == list(range(201, 210))
