import numpy as np
import pytest

from pictures import frames, number_of
from upscaler import media
from upscaler.refine import areas, shots


def test_hard_cuts_are_found(video):
    source = media.probe(video((30, 40, 25)))
    assert shots.find_cuts(source) == ([0, 30, 70], source) and source.frames == 95


def test_a_cut_between_dark_shots_is_found(tmp_path):
    with media.Writer(tmp_path / "dark.mp4", 320, 180, 24.0, crf=6, preset="veryfast") as writer:
        for index in range(60):
            picture = np.full((180, 320, 3), 3, np.uint8)
            lit = slice(20, 160) if index < 30 else slice(160, 300)
            picture[:, lit] = 24
            picture[100:110, 10 + index:20 + index] = 40
            writer.write(picture)
    assert shots.find_cuts(media.probe(tmp_path / "dark.mp4"))[0] == [0, 30]


# Measured in a film trailer: the jump, the median and the most of the 6 before and of the 6 after, how bright it is
# before and after.
@pytest.mark.parametrize("jump, before, after, light, cut", [
    (11.3, (0.3, 0.4), (0.2, 0.3), (14.0, 12.9), True),        # a dark shot to a dark shot
    (8.7, (0, 0), (0, 0), (0.5, 8.8), True),                   # a title to the next one
    (41.6, (6.1, 7.3), (2.7, 3.4), (37.9, 63.4), True),
    (9.4, (8.8, 9.2), (1.2, 1.5), (123.7, 133.1), False),      # the end of a fade
    (11.2, (8.3, 10.7), (3.0, 5.5), (103.3, 108.0), False),    # fast movement
    (18.5, (14.3, 17.7), (14.0, 17.7), (109.1, 107.0), False),
    (7.4, (3.7, 5.9), (3.0, 5.8), (53.5, 53.2), False),
    (11.3, (0.3, 0.4), (0.2, 0.3), (90.0, 95.0), False),       # a word that appears in a still picture
])
def test_what_counts_as_a_cut(jump, before, after, light, cut):
    six = [[middle] * 5 + [most] for middle, most in (before, after)]
    assert shots.is_cut([0.0, *six[0], jump, *six[1]], [light[0]] * 7 + [light[1]] * 7, 7) is cut


def test_a_steady_shot_has_no_cut(video):
    assert shots.find_cuts(media.probe(video((60,))))[0] == [0]


@pytest.mark.parametrize("frames, length", [(1, 17), (17, 17), (18, 25), (25, 25), (30, 33), (481, 481)])
def test_length_the_model_takes(frames, length):
    assert shots.padded(frames) == length


@pytest.mark.parametrize("fps, handed_over", [(24000 / 1001, 24000 / 1001), (25, 25), (30, 30), (12, 24), (60, 30), (50, 30)])
def test_speed_the_model_takes(fps, handed_over):
    assert shots.model_fps(fps) == handed_over


def test_cut_and_join_gives_the_same_video(video, tmp_path):
    source = media.probe(video((30, 41), fps=50))
    parts = [(0, 30), (30, 71)]
    files = [str(tmp_path / f"{number}.mp4") for number in range(2)]
    shots.cut_shots(source, parts, files)
    assert [media.probe(file).frames for file in files] == [33, 41]
    assert media.probe(files[0]).fps == pytest.approx(30)
    assert [number_of(frame) for frame in frames(files[1])] == list(range(30, 71))
    joined = media.probe(shots.join(source, [(0, 30, None), (30, 71, files[1])], tmp_path / "joined.mp4"))
    assert joined.frames == 71 and joined.fps == pytest.approx(50)
    seen = frames(joined.path)
    assert [number_of(frame) for frame in seen] == list(range(71))
    assert np.abs(np.stack(seen).astype(int) - np.stack(frames(source.path))).mean() < 2


def test_a_short_piece_holds_its_last_picture(video, tmp_path):
    source = media.probe(video((40,)))
    short = video((30,), name="short.mp4", sound=False)
    seen = [number_of(frame) for frame in frames(shots.join(source, [(0, 40, short)], tmp_path / "joined.mp4"))]
    assert seen == [*range(30), *[29] * 10]


def test_a_box_changes_only_its_place(video, tmp_path):
    source = media.probe(video((20,), width=640, height=360))
    box = areas.area_box(640, 360, 320, 200, 0.3)
    cut = str(tmp_path / "cut.mp4")
    assert areas.cut_area(source, box, cut) == 20
    white = str(tmp_path / "white.mp4")
    with media.Writer(white, areas.TILE_W, areas.TILE_H, 24) as writer:
        for _ in range(20):
            writer.write(np.full((areas.TILE_H, areas.TILE_W, 3), 255, np.uint8))
    before, after = frames(source.path), frames(areas.paste_back(source, source, [(box, media.probe(white))], str(tmp_path / "laid.mp4")))
    x, y, w, h = box
    assert len(after) == 20
    assert after[9][y + h // 2, x + w // 2].min() > 250
    outside = np.ones((360, 640), bool)
    outside[y - 4:y + h + 4, x - 4:x + w + 4] = False
    assert np.abs(after[9].astype(int) - before[9])[outside].mean() < 1.5


def test_an_untouched_box_leaves_no_trace(video, tmp_path):
    """Cut out, not changed, laid back: the picture stays the same, also at another size."""
    source = media.probe(video((20,), width=640, height=360))
    boxes = [areas.area_box(640, 360, 200 + index * 4, 150, 0.4) for index in range(20)]
    cut = str(tmp_path / "cut.mp4")
    areas.cut_area(source, boxes, cut)
    after = frames(areas.paste_back(source, source, [(boxes, media.probe(cut))], str(tmp_path / "laid.mp4")))
    for before, now in zip(frames(source.path), after):
        assert np.abs(now.astype(int) - before).mean() < 1.5
