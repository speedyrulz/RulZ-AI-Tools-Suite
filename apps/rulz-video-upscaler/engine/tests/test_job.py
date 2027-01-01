"""Whole renders with a stand-in for the model: everything around it is the real engine."""
import os
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pictures import frames, number_of, scene
from stand_in import StandIn
from upscaler import job as jobs
from upscaler import media
from upscaler.errors import UserError
from upscaler.job import Job
from upscaler.work import Work


class Bench:
    def __init__(self, tmp_path, work):
        self.work, self.output = work, tmp_path / "results"
        self.model = StandIn(work.path("wangp"))
        self.events = []

    def job(self, source, **facts):
        spec = {"source": source, "mode": "upscale", "speed": "fast", "size": "fullhd", "how": "one", "cuts": [0], "skipped": [],
                "output": str(self.output), "boxes": [], **facts}
        self.events = []
        return Job(spec, self.work, self.model, self.events.append)

    def run(self, source, **facts):
        self.job(source, **facts).run()
        return self.last

    @property
    def last(self):
        return self.events[-1]

    def done(self, source, **facts):
        end = self.run(source, **facts)
        assert end["state"] == "done", end["error"]
        return end["result"]


@pytest.fixture
def bench(tmp_path, work, monkeypatch):
    monkeypatch.setattr(jobs.media, "print", lambda *args: None, raising=False)
    return Bench(tmp_path, work)


def box(name="Face", keys=None, **facts):
    return {"id": name, "name": name, "text": "", "photo": None, "size": 0.3, "trust": 1.0, "moves": False, "keys": keys or {"0": [160, 90]}, **facts}


def numbers(file):
    return [number_of(frame) for frame in frames(file)]


# ---- videos ----

def test_a_single_shot_is_not_encoded_again(bench, video):
    source = video((30,), fps=30000 / 1001)
    result = bench.done(source)
    assert result["files"] == [str(bench.output / "clip_fullhd.mp4")] and result["before"] == source
    assert (result["kind"], result["width"], result["height"], result["playable"], result["note"]) == ("video", 480, 272, True, None)
    made = media.probe(result["files"][0])
    assert made.audio and made.frames == 30 and made.fps == pytest.approx(30000 / 1001, abs=0.001)
    assert numbers(made.path) == list(range(30))
    settings, how = bench.model.jobs[0]
    assert settings["resolution"] == "1920x1088" and settings["video_length"] == 41 and settings["guidance_phases"] == 1
    assert how == {"kind": "room", "tiles": "quality", "plain": True, "from_video": True, "spare": 8, "still": None}
    part = next(bench.work.path("parts").iterdir())
    assert all(np.array_equal(a, b) for a, b in zip(frames(part), frames(made.path)))


@pytest.mark.parametrize("fps, handed_over", [(60, 30), (12, 24), (25, 25)])
def test_every_picture_and_the_speed_stay(bench, video, fps, handed_over):
    made = media.probe(bench.done(video((40,), fps=fps))["files"][0])
    assert made.fps == pytest.approx(fps, abs=0.01) and numbers(made.path) == list(range(40))
    # with cuts it is joined, and that has to come out the same
    made = media.probe(bench.done(video((30, 30), name="two.mp4", fps=fps), cuts=[0, 30])["files"][0])
    assert made.fps == pytest.approx(fps, abs=0.01) and numbers(made.path) == list(range(60))


def test_a_very_short_video(bench, video):
    made = media.probe(bench.done(video((9,)))["files"][0])
    assert numbers(made.path) == list(range(9))


def test_shots_are_rendered_one_by_one_and_joined(bench, video):
    source = video((30, 45, 20))
    end = bench.run(source, cuts=[0, 30, 75], skipped=[30])
    result = end["result"]
    assert len(bench.model.jobs) == 2 and [settings["video_length"] for settings, _ in bench.model.jobs] == [41, 33]
    made = media.probe(result["files"][0])
    assert made.audio and (made.width, made.height) == (480, 272) and numbers(made.path) == list(range(95))
    assert [event["shot"] for event in bench.events if event["shot"]][0] == {"n": 1, "of": 2}


def test_shots_as_files_of_their_own(bench, video):
    source = video((30, 45, 20))
    result = bench.done(source, cuts=[0, 30, 75], skipped=[0], how="apart", boxes=[box(keys={"40": [160, 90]})])
    assert [os.path.basename(file) for file in result["files"]] == ["clip_fullhd_shot02.mp4", "clip_fullhd_shot03.mp4"]
    assert numbers(result["files"][0]) == list(range(30, 75)) and numbers(result["files"][1]) == list(range(75, 95))
    first, before = media.probe(result["files"][0]), media.probe(result["before"])
    assert first.audio and before.audio and before.frames == first.frames == 45 and before.fps == first.fps
    assert numbers(before.path) == list(range(30, 75))
    assert result["spots"][0]["points"][0][0] == 0 and result["spots"][0]["points"][-1][0] == 1


def test_nothing_is_overwritten(bench, video):
    source = video()
    assert [os.path.basename(bench.done(source)["files"][0]) for _ in range(3)] == ["clip_fullhd.mp4", "clip_fullhd (2).mp4", "clip_fullhd (3).mp4"]
    assert len(bench.model.jobs) == 1


# ---- boxes ----

def white(frame, how):
    return np.full_like(frame, 255) if how["kind"] == "area" else frame


def test_a_box_is_laid_over_the_picture(bench, video):
    bench.model.change = white
    source = video((30,), width=640, height=360)
    result = bench.done(source, boxes=[box("Sign", {"0": [320, 200]}, text="a red sign, {seed}", trust=0.7)])
    settings, how = bench.model.jobs[1]
    assert (settings["resolution"], how["kind"], settings["denoising_strength"]) == ("1024x576", "area", 0.7)
    assert settings["prompt"].startswith("a red sign, (seed). Sharp")
    picture = frames(result["files"][0])[10]
    height, width = picture.shape[:2]
    assert picture[int(200 / 360 * height), width // 2].min() > 250
    assert result["spots"] == [{"name": "Sign", "width": 0.3, "points": result["spots"][0]["points"]}]
    assert result["spots"][0]["points"][0] == pytest.approx([0, 0.5, 0.5556], abs=0.003)


def test_only_the_boxes(bench, video):
    bench.model.change = white
    source = video((30, 30), width=640, height=360)
    result = bench.done(source, mode="objects", cuts=[0, 30], boxes=[box(keys={"35": [320, 200]})])
    assert [how["kind"] for _, how in bench.model.jobs] == ["area"]
    assert os.path.basename(result["files"][0]) == "clip_objects.mp4" and (result["width"], result["height"]) == (640, 360)
    before, after = frames(source), frames(result["files"][0])
    assert after[10][200, 320].max() < 250 and after[40][200, 320].min() > 250
    assert np.abs(after[10].astype(int) - before[10]).mean() < 1.5


def test_a_moving_box_follows_its_keys(bench, video):
    bench.model.change = white
    source = video((41,), width=640, height=360)
    result = bench.done(source, mode="objects", boxes=[box(keys={"0": [150, 200], "40": [490, 200]}, moves=True)])
    after = frames(result["files"][0])
    assert after[0][200, 150].min() > 250 > after[0][200, 490].max()
    assert after[40][200, 490].min() > 250 > after[40][200, 150].max()


def test_the_photo_of_a_box(bench, video, tmp_path):
    photo = media.save_image(scene(3, 0, 200, 300), tmp_path / "me.png")
    seen = []
    bench.model.change = lambda frame, how: seen.append(media.read_image(how["reference"]).shape) or frame if how.get("reference") else frame
    bench.done(video(), mode="objects", boxes=[box(photo=photo)])
    assert seen[0] == (576, 1024, 3)
    os.remove(photo)
    assert "photo of Face" in bench.run(video(), mode="objects", boxes=[box(photo=photo)])["error"]


# ---- kept parts ----

def test_only_what_changed_is_rendered_again(bench, video):
    source = video((30, 30))
    facts = {"cuts": [0, 30], "boxes": [box("A"), box("B", {"40": [100, 80]})]}
    bench.done(source, **facts)
    assert len(bench.model.jobs) == 4
    bench.done(source, **facts)
    assert len(bench.model.jobs) == 4 and bench.last["kept"] == 4
    facts["boxes"][1]["text"] = "a face"
    bench.done(source, **facts)
    assert len(bench.model.jobs) == 5 and bench.last["kept"] == 3
    bench.done(source, **{**facts, "speed": "full"})
    assert len(bench.model.jobs) == 7
    bench.done(source, **{**facts, "speed": "full", "skipped": [30]})
    assert len(bench.model.jobs) == 7


def test_a_failed_render_keeps_what_was_finished(bench, video):
    source = video((30, 30))
    real = bench.model.render

    def second_fails(*args):
        if len(bench.model.jobs) == 1:
            bench.model.fail = "The graphics card ran out of memory."
        return real(*args)
    bench.model.render = second_fails
    end = bench.run(source, cuts=[0, 30])
    assert (end["state"], end["error"], end["result"]) == ("error", "The graphics card ran out of memory.", None)
    assert os.listdir(bench.output) == [] and os.listdir(bench.work.path("wangp")) == []
    bench.model.fail, bench.model.render = None, real
    bench.done(source, cuts=[0, 30])
    assert bench.last["kept"] == 1


def test_stop(bench, video):
    source = video((30, 30))
    job = bench.job(source, cuts=[0, 30])
    real = bench.model.render

    def stopping(*args):
        if len(bench.model.jobs) == 1:
            assert job.stop() and not job.stop()
        return real(*args)
    bench.model.render = stopping
    job.run()
    states = [event["state"] for event in bench.events]
    assert states[-1] == "stopped" and "stopping" in states and bench.last["error"] is None
    assert os.listdir(bench.output) == [] and len(list(bench.work.path("parts").iterdir())) == 1
    assert not job.stop()


def test_stop_before_it_began(bench, video):
    job = bench.job(video())
    job.stop()
    job.run()
    assert bench.last["state"] == "stopped" and not bench.model.jobs


# ---- staying true to the clip ----

def test_the_clip_is_kept_where_the_model_broke_it(bench, video):
    """And switching that on or off needs no new render."""
    bench.model.change = white
    source = video((30, 30), width=640, height=360)
    facts = {"cuts": [0, 30], "boxes": [box()]}
    before, free = frames(source), bench.done(source, **facts)
    assert frames(free["files"][0])[10][64:72, 110:130].min() > 245 and free["note"] is None and len(bench.model.jobs) == 3
    for file in bench.work.path("shots").iterdir():  # the clip's own pictures are needed again, also when somebody cleaned up
        file.unlink()
    true = bench.done(source, **facts, faithful=True)
    assert len(bench.model.jobs) == 3 and bench.last["kept"] == 3
    after = frames(true["files"][0])
    assert len(after) == 60 and (true["width"], true["height"]) == (free["width"], free["height"])
    for index in (0, 10, 29, 30, 59):  # nothing of the shot beside it either
        assert np.abs(media.resize(after[index], 640, 360).astype(int) - before[index]).mean() < 4
    assert re.fullmatch(r"In about \d+% of the image the model did not match your video, so your video was kept there\. Inside your boxes: Face about \d\d%\. "
                        r"To see all that the model made, switch Stay true to the clip off and press Start again: that needs no new render\.", true["note"])


def test_a_small_box_that_was_given_back_is_told(bench, video):
    """It is less than a hundredth of the image, but all that the person waited for."""
    bench.model.change = white
    source = video((30,), width=640, height=360)
    boxes = [dict(box("Sign", {"0": [320, 200]}), size=0.05), dict(box("", {"0": [100, 200]}), id="other", size=0.05)]
    note = bench.done(source, mode="objects", boxes=boxes, faithful=True)["note"]
    assert re.match(r"In about \d% of the image the model did not match your video, so your video was kept there\. Inside your boxes: Sign about \d+%, Box 2 about \d+%\. To see", note)
    made = []
    bench.model.change = lambda frame, how: made.append(1) or (white(frame, how) if len(made) <= 12 else frame)  # only at the start
    note = bench.done(video((30,), name="b.mp4", width=1280, height=720), mode="objects", boxes=boxes[:1], faithful=True)["note"]
    assert note.startswith("In less than 1% of the image the model did not match your video, so your video was kept there. Inside your boxes: Sign about ")


def test_staying_true_leaves_a_good_render_alone(bench, video):
    result = bench.done(video(fps=60), faithful=True)
    made = media.probe(result["files"][0])
    assert result["note"] is None and numbers(made.path) == list(range(30)) and made.audio and made.fps == pytest.approx(60, abs=0.01)


def test_staying_true_outside_the_boxes_changes_nothing(bench, video):
    source = video((41,), width=640, height=360)
    after = frames(bench.done(source, mode="objects", boxes=[box(keys={"0": [320, 200]})], faithful=True)["files"][0])
    assert np.abs(after[10][:, :150].astype(int) - frames(source)[10][:, :150]).mean() < 1.5


def test_a_picture_stays_true_too(bench, tmp_path):
    source = media.save_image(scene(1, 77, 640, 360), tmp_path / "photo.png")
    bench.model.change = lambda frame, how: np.full_like(frame, 255)
    assert media.read_image(bench.done(source)["files"][0]).min() > 250
    result = bench.done(source, faithful=True)
    assert "Stay true to the picture" in result["note"]
    assert number_of(media.read_image(result["files"][0])) == 77 and "your picture" in result["note"] and len(bench.model.jobs) == 1


def test_hdr_is_never_mixed_with_the_clip(bench, video):
    result = bench.done(video(), mode="hdr", faithful=True)
    assert result["hdr"] and result["note"] is None


# ---- pictures ----

def test_a_picture(bench, tmp_path):
    source = media.save_image(scene(1, 77, 400, 301), tmp_path / "photo.jpg")
    result = bench.done(source, size="2k", speed="full")
    assert result["files"] == [str(bench.output / "photo_2k.png")] and result["kind"] == "image"
    picture = media.read_image(result["files"][0])
    assert picture.shape[:2] == (result["height"], result["width"]) and number_of(picture) == 77
    settings, how = bench.model.jobs[0]
    assert settings["video_length"] == 17 and how["tiles"] == "quality" and how["still"].endswith(".png")


def test_the_boxes_of_a_large_picture_are_cut_from_the_picture_itself(bench, tmp_path):
    whole = scene(1, 5, 6000, 3000)
    whole[1400:1600, 2900:3100] = np.indices((200, 200)).sum(axis=0)[..., None] % 2 * 255  # finer than a smaller copy can hold
    source = media.save_image(whole, tmp_path / "large.png")
    seen = []
    bench.model.change = lambda frame, how: seen.append(frame.copy()) or np.full_like(frame, 255)
    result = bench.done(source, mode="objects", boxes=[box(keys={"0": [3000, 1500]}, size=0.17)])
    assert seen[0][280:290, 500:510].std() > 60
    picture = media.read_image(result["files"][0])
    assert picture.shape == whole.shape and picture[1500, 3000].min() == 255
    assert np.array_equal(picture[:900], whole[:900])


def test_a_picture_without_the_saved_still(bench, tmp_path):
    """The model's own pixels could not be saved: the middle of its clip is used."""
    source = media.save_image(scene(1, 9, 320, 180), tmp_path / "photo.png")
    real = bench.model.render
    bench.model.render = lambda settings, how, *rest: real(settings, {**how, "still": None}, *rest)
    assert number_of(media.read_image(bench.done(source)["files"][0])) == 9


# ---- HDR ----

def test_hdr_is_one_render_of_the_whole_video(bench, video):
    source = video((30, 30))
    result = bench.done(source, mode="hdr", cuts=[0, 30], skipped=[30], boxes=[box()], how="apart")
    assert os.path.basename(result["files"][0]) == "clip_fullhd_hdr.mp4" and result["spots"] == []
    settings, how = bench.model.jobs[0]
    assert len(bench.model.jobs) == 1 and settings["video_prompt_type"] == "|VG&" and how["tiles"] == "quality"
    assert result["hdr"] and not result["playable"]
    made = media.probe(result["files"][0])
    assert made.audio and made.frames == 60 and "smpte2084" in made.pixels
    # an HDR video as the source: upscaling gives normal colours and says so, HDR has nothing to do
    assert "already HDR" in bench.run(made.path, mode="hdr")["error"]
    normal = bench.done(made.path)
    assert normal["note"] and not normal["hdr"] and media.probe(normal["files"][0]).frames == 60
    assert os.path.isfile(bench.work.preview(made.path))


def test_hdr_says_what_it_cannot_do(bench, video, tmp_path, monkeypatch):
    picture = media.save_image(scene(1, 1, 64, 64), tmp_path / "a.png")
    assert bench.run(picture, mode="hdr")["error"] == "HDR works on videos only."
    monkeypatch.setattr(jobs, "HDR_LONGEST", 20)
    assert "up to 20 frames" in bench.run(video(), mode="hdr")["error"]


def test_halves_of_an_ended_engine_go_away(tmp_path):
    for name in ("previews/a.12.part.mp4", "shots/b.part.mp4", "parts/whole.mp4"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text("x")
    Work(tmp_path)
    assert [file.name for file in tmp_path.rglob("*") if file.is_file()] == ["whole.mp4"]


def test_an_ended_render_leaves_no_photos(tmp_path):
    for name in ("wangp/1a_photo.png", "wangp/session/cut.mp4", "parts/box_1.mp4", "skin/2b/faces.npz", "cuts.json"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("x")
    Work(tmp_path)
    assert sorted(file.name for file in tmp_path.rglob("*") if file.is_file()) == ["box_1.mp4", "cuts.json", "faces.npz"]


def test_hdr_needs_the_pcs_memory(bench, video, monkeypatch):
    monkeypatch.setattr(jobs, "HDR_LONGEST", 3000)
    monkeypatch.setattr(jobs, "computer_memory", lambda: 8.5)  # 60 frames of 1920x1088 need 0.7 GB
    said = bench.run(video((30, 30)), mode="hdr", size="fullhd")["error"]
    assert "needs about 1 GB, and the PC has 8 GB. About 1 seconds of it fit" in said and "Full HD" not in said
    assert "pick Full HD" in bench.run(video((30, 30)), mode="hdr", size="2k")["error"]
    monkeypatch.setattr(jobs, "computer_memory", lambda: None)
    assert bench.run(video((30, 30)), mode="hdr")["state"] == "done"


@pytest.mark.parametrize("windows, first, second", [(4, 0.38, 0.85), (6, 0.31, 0.88), (9, 0.24, 0.90)])
def test_the_second_pass_counts_by_its_windows(windows, first, second):
    share = [jobs.share_of_render(percent, windows) for percent in (0, 20, 85, 95)] + [jobs.share_of_render(percent, windows, True) for percent in (20, 85, 95, 98, 100)]
    assert share == sorted(share) and (share[0], share[-1]) == (0.0, 1.0)
    assert share[2] == share[3] == share[4] == pytest.approx(first, abs=0.01) and share[5] == share[6] == pytest.approx(second, abs=0.05)
    assert [jobs.share_of_render(percent) for percent in (20, 85, 98)] == [0.08, 0.86, 1.0]


def test_the_end_of_the_first_pass_is_not_the_end(bench, video, monkeypatch):
    """HDR makes a draft first. WanGP says "VAE Decoding" and 95 at the end of both passes."""
    monkeypatch.setattr(jobs, "PAUSE", 0)  # every message, also one that comes right after another
    bench.done(video((60,)), mode="hdr")
    at = {}
    for event in bench.events:
        at.setdefault(event["detail"], event["progress"])
    assert at["Enlarging the draft"] < 0.4 < at["Turning it into pictures"]


# ---- what the person is told ----

def test_progress_goes_forward_to_the_end(bench, video, monkeypatch):
    monkeypatch.setattr(jobs, "PAUSE", 0)
    bench.done(video((30, 30)), cuts=[0, 30], boxes=[box()])
    progress = [event["progress"] for event in bench.events]
    assert progress == sorted(progress) and progress[-1] == 1.0 and 0.2 < progress[len(progress) // 2] < 0.95
    assert {event["state"] for event in bench.events} == {"running", "done"}
    parts = [event["part"] for event in bench.events if event["part"]]
    assert parts[-1] == {"n": 3, "of": 3}
    keys = {"id", "state", "stage", "detail", "progress", "elapsed", "left", "part", "shot", "download", "kept", "result", "error"}
    assert all(set(event) == keys for event in bench.events)
    assert any(event["detail"] == "Refining" for event in bench.events)
    download = next(event["download"] for event in bench.events if event["download"])
    assert download == {"name": "a.safetensors", "done": 5, "total": 10, "speed": 2} and bench.last["download"] is None


def test_the_app_is_told_at_a_calm_pace(monkeypatch):
    told, clock = [], SimpleNamespace(monotonic=lambda: clock.now, now=100.0)
    monkeypatch.setattr(jobs, "time", clock)
    progress = jobs.Progress("a", told.append)
    for moment, detail in ((100.0, "one"), (100.1, "two"), (100.3, "three"), (100.4, "four")):
        clock.now = moment
        progress.change(detail=detail)
    progress.change(state="done")
    assert [(event["detail"], event["state"]) for event in told] == [("one", "starting"), ("three", "starting"), ("four", "done")]


@pytest.mark.parametrize("said, step, told", [
    ("Loading... ", None, "Loading the model"), ("Loading - Pinning Transformer Model to Reserved RAM", 3, "Loading the model"),
    ("Denoising First Phase | 2.5s / 2.6s", 3, "Refining, first pass 3/8"), ("Denoising First Step - Pinning Model to Reserved RAM", 1, "Refining 1/8"),
    ("Sliding Window 2/3 - Denoising | 1s", 1, "Refining 1/8"),
    ("Converting SDR to HDR (phase 2)", None, "Changing to HDR, second pass"), ("VAE Decoding | 3s / 3s", 8, "Turning it into pictures"),
    ("Saving file /home/me/a.mp4", None, ""), ("Something new", None, "Something new"), (None, None, ""),
])
def test_status_in_plain_words(said, step, told):
    assert jobs.plain_status(said, SimpleNamespace(current_step=step, total_steps=8)) == told


@pytest.mark.parametrize("facts, words", [
    ({"mode": "objects"}, "draw a box"), ({"mode": "nonsense"}, "Unknown mode"), ({"size": "8k"}, "Unknown size"), ({"output": ""}, "Pick a folder"),
    ({"source": "gone.mp4"}, "not there any more"), ({"boxes": [{"id": "a"}]}, "Box 1 is not complete"),
])
def test_wrong_starts_are_refused_at_once(bench, video, facts, words):
    source = facts.pop("source", None) or video()
    with pytest.raises(UserError, match=words):
        bench.job(source, **facts)


def test_every_shot_left_out(bench, video):
    source = video((30, 30))
    assert "at least one shot" in bench.run(source, cuts=[0, 30], skipped=[0, 30])["error"]
    only_second = bench.run(source, mode="objects", cuts=[0, 30], skipped=[30], boxes=[box(keys={"40": [100, 90]})])
    assert "a shot that is turned on" in only_second["error"]


def test_a_folder_that_cannot_be_written(bench, video, tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    with pytest.raises(UserError, match="Could not write to the folder"):
        bench.job(video(), output=str(blocker / "results"))


def test_names_stay_inside_the_folder(bench, video):
    source = video(name="a.b  c.mp4")
    assert Path(bench.done(source)["files"][0]).name == "a.b  c_fullhd.mp4"
