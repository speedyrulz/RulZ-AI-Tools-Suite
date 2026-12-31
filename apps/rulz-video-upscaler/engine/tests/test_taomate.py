"""TaoMate around its model: what it is told, its light and colours, and whole jobs with a stand-in for WanGP."""
import numpy as np
import pytest

from pictures import frames, number_of, scene
from test_job import bench  # noqa: F401
from upscaler import job as jobs
from upscaler import media
from upscaler.errors import UserError
from upscaler.refine import taomate

GIVEN = {"photos": [], "text": "", "repaint": 0.65}


@pytest.mark.parametrize("count", [1, 17, 22, 23, 45, 120, 361, 362, 363, 600, 1000, 3000])
def test_a_shot_is_one_piece_as_long_as_possible(count):
    part = taomate.part_for(count)
    size, meet = part["window_size"], part["window_overlap"]
    assert (size - 5) % 17 == 0 and 22 <= size <= taomate.LONGEST and 1 <= meet <= size // 2
    pieces = taomate.pieces(count)
    assert size + (pieces - 1) * (size - meet) >= count and (pieces == 1) == (count <= taomate.LONGEST)
    assert pieces == 1 or meet == taomate.MEET


def test_words():
    assert taomate.words([], "") == taomate.DETAIL
    assert taomate.words(["Ana, the woman in red.", "  "], "A  street\nat night. ") == (
        "The video shows Ana, the woman in red, exactly as in <Picture 1>; the subject, exactly as in <Picture 2>. A street at night. " + taomate.DETAIL)


def test_photos_of_a_shot():
    every, second, lost = ({"photo": name, "text": "", "shot": shot} for name, shot in (("a", None), ("b", 30), ("c", 99)))
    assert taomate.photos_for([every, second, lost], 0, {0, 30}) == [every, lost]
    assert taomate.photos_for([every, second, lost], 30, {0, 30}) == [every, second, lost]


def test_a_dark_clip_is_brightened_and_comes_back():
    dark, light = np.full((4, 4, 3), 25, np.uint8), np.full((4, 4, 3), 130, np.uint8)
    assert taomate.lift_for(light) == 1.0 and taomate.lift_for(np.zeros((4, 4, 3))) == taomate.lift_for(dark) == 3.0
    same, back = taomate.curves(1.0)
    assert list(same) == list(back) == list(range(256))
    brighter, back = taomate.curves(3.0)
    assert (brighter.astype(int) >= np.arange(256)).all() and brighter[25] > 40
    assert np.abs(back[brighter].astype(int) - np.arange(256)).max() <= 2


@pytest.mark.parametrize("width, height, sides", [(640, 360, (0, 12, 0, 12)), (558, 232, (41, 12, 41, 12)), (639, 257, (0, 63, 1, 64)), (1024, 512, (0, 0, 0, 0))])
def test_the_border_goes_up_to_a_multiple_of_128(width, height, sides):
    left, top, right, bottom = taomate.border(width, height)
    assert (left, top, right, bottom) == sides and (width + left + right) % 128 == (height + top + bottom) % 128 == 0


def test_light_and_colours_are_those_of_the_original():
    original = np.full((270, 480, 3), (90, 120, 150), np.uint8)
    made = np.full_like(original, (150, 90, 60))
    made[::2] += 20  # fine detail
    out = taomate.original_colours(made, original).astype(int)
    assert np.abs(out.reshape(-1, 3).mean(0) - (90, 120, 150)).max() < 1
    assert abs((out[100] - out[101]).mean() - 20) < 1


@pytest.mark.parametrize("wrong", [None, {}, {"photos": [{}], "repaint": 0.5}, {"photos": [], "repaint": "much"}, {"photos": 5, "repaint": 0.5}])
def test_what_is_not_complete_is_refused(wrong):
    with pytest.raises(UserError, match="not complete"):
        jobs.read_taomate(wrong)


def test_limits():
    photo = {"photo": "a.png", "text": "x", "shot": 3}
    assert jobs.read_taomate({"photos": [photo], "repaint": 5})["repaint"] == 0.9
    with pytest.raises(UserError, match="6 photos"):
        jobs.read_taomate({"photos": [photo] * 7, "repaint": 0.5})


def photo_of(tmp_path, number):
    return media.save_image(scene(number, 1, 90, 60), tmp_path / f"photo{number}.png")


def test_a_whole_job(bench, video, tmp_path):  # noqa: F811
    source, photo = video((30,), width=640, height=360), photo_of(tmp_path, 1)
    result = bench.done(source, mode="taomate", speed="full", faithful=True,
                        taomate={"photos": [{"photo": photo, "text": "Ana", "shot": None}], "text": "She sings.", "repaint": 0.5})
    assert result["files"] == [str(bench.output / "clip_fullhd_taomate.mp4")] and (result["width"], result["height"]) == (480, 270)
    made = media.probe(result["files"][0])
    assert made.audio and [number_of(frame) for frame in frames(made.path)] == list(range(30))
    settings, how = bench.model.jobs[0]
    assert settings["spatial_upsampling"] == "taomaterefvsr*3" and settings["mode"] == "edit_postprocessing" and len(bench.model.jobs) == 1
    assert settings["spatial_postprocessing_parameters"] == {"prompt": how["words"], "refvsr_strength": 0.5, "refvsr_steps": 2, "refvsr_tiling": "Off"}
    assert how["words"].startswith("The video shows Ana, exactly as in <Picture 1>. She sings. Crisp") and how["inside"] == (640, 360)
    assert bench.model.clips[0].audio and bench.model.clips[0].frames == 30
    assert bench.model.clips[0].tags[0] == 6  # as its numbers are, not as the source says
    note = media.run(["-i", made.path, "-f", "ffmetadata", str(tmp_path / "note.txt")])
    assert note[0] and "MiniMax H3" in (tmp_path / "note.txt").read_text() and "LTX" not in (tmp_path / "note.txt").read_text()
    bar = [event["progress"] for event in bench.events]
    assert bar == sorted(bar) and bar[-1] == 1


def test_its_steps_in_words():
    told = [jobs.taomate_step(*step) for step in (("Preparing Source Video", None, None), ("VAE Encoding", 5, 10), ("Encoding Text Prompt", None, None), ("TaoMate-RefVSR", 0, 2),
                                                  ("TaoMate-RefVSR Denoising Tiled", 4, 8), ("Decoding Restored Video", None, None),
                                                  ("VAE Decoding", 3, 10))]
    assert [words for _, words in told] == ["Reading the clip", "Reading the clip", "Reading the words", "Redrawing", "Redrawing 4/8", "Turning it into pictures", "Turning it into pictures"]
    assert told[-1][0] > told[-2][0] and [share for share, _ in told] == sorted(share for share, _ in told) and jobs.taomate_step("Something new", 1, 2) is None


def test_another_speed_is_silent(bench, video):  # noqa: F811
    made = media.probe(bench.done(video(fps=60), mode="taomate", taomate=GIVEN)["files"][0])
    assert made.audio and made.fps == pytest.approx(60, abs=0.01)
    assert not bench.model.clips[0].audio


def test_only_what_changed_is_drawn_again(bench, video, tmp_path):  # noqa: F811
    source, one, two = video((30, 30)), photo_of(tmp_path, 1), photo_of(tmp_path, 2)
    how = {"mode": "taomate", "cuts": [0, 30]}
    bench.done(source, **how, taomate=GIVEN)
    assert len(bench.model.jobs) == 2
    bench.done(source, **how, taomate=GIVEN)
    assert len(bench.model.jobs) == 2
    second = {"photo": one, "text": "Ana", "shot": 30}
    bench.done(source, **how, taomate={**GIVEN, "photos": [second]})
    assert len(bench.model.jobs) == 3 and "Ana" in bench.model.jobs[2][1]["words"]
    bench.done(source, **how, taomate={**GIVEN, "photos": [{**second, "photo": two}]})  # another picture, the same words
    assert len(bench.model.jobs) == 4
    bench.done(source, **how, taomate={**GIVEN, "repaint": 0.4})
    assert len(bench.model.jobs) == 6


def test_a_full_card_gets_smaller_parts(bench, video):  # noqa: F811
    bench.model.fits = ("2x2",)
    bench.done(video(), mode="taomate", taomate=GIVEN)
    assert [how["tiling"] for _, how in bench.model.jobs] == ["Off", "2x2"]
    bar = [event["progress"] for event in bench.events]
    assert bar == sorted(bar)
    bench.model.fits = ()
    end = bench.run(video(name="other.mp4"), mode="taomate", taomate=GIVEN)
    assert end["state"] == "error" and "graphics card" in end["error"] and len(bench.model.jobs) == 4


def test_a_small_card_starts_with_smaller_parts(bench, video, monkeypatch):  # noqa: F811
    monkeypatch.setattr(jobs, "card_memory", lambda: 12.0)
    bench.done(video(), mode="taomate", taomate=GIVEN)
    assert [how["tiling"] for _, how in bench.model.jobs] == ["2x2"]


def test_a_photo_that_is_gone(bench, video, tmp_path):  # noqa: F811
    end = bench.run(video(), mode="taomate", taomate={**GIVEN, "photos": [{"photo": str(tmp_path / "gone.png"), "text": "Ana", "shot": None}]})
    assert end["state"] == "error" and "(Ana)" in end["error"] and not bench.model.jobs


def test_videos_only(bench, tmp_path):  # noqa: F811
    end = bench.run(photo_of(tmp_path, 1), mode="taomate", taomate=GIVEN)
    assert end["error"] == "TaoMate works on videos only."
