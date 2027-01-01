"""The arithmetic of a box that goes with a face. Following a real picture needs scipy: see skin_checks.py."""
import numpy as np
import pytest

from pictures import number_of
from upscaler import media
from upscaler.errors import UserError
from upscaler.skin import box
from upscaler.skin.box import GAP, all_faces, box_places, calm, choose_keys, glide, one_way

WIDE = np.array([400, 225])


def at(x, y=100.0, tall=50.0):
    """Points of a face with this middle and height."""
    points = np.zeros((478, 3))
    points[:468, 0], points[:468, 1] = np.linspace(x - 20, x + 20, 468), np.linspace(y - tall / 2, y + tall / 2, 468)
    return points


@pytest.mark.parametrize("count", [1, 2, 3, 50, 400])
def test_few_places_are_enough(count):
    time = np.arange(count)
    path = np.stack([600 + 300 * np.sin(time / 15), 300 + 40 * np.sin(time / 9)], 1)
    keys = choose_keys(path, WIDE)
    assert keys[0] == 0 and keys[-1] == count - 1 and len(keys) <= max(count / 3, 3)
    assert (np.abs(glide(keys, path) - path) / WIDE).max() <= 0.02
    assert choose_keys(np.tile(path[:1], (count, 1)), WIDE) == [0, count - 1][:count]


def test_up_and_down_counts_by_the_height_of_the_box():
    path = np.zeros((21, 2))
    path[:, 1] = (10 - np.abs(np.arange(21) - 10)) * 0.003 * WIDE[1]  # less than 2% of the width
    assert choose_keys(path, WIDE) == [0, 10, 20]


def test_a_wild_path_gets_no_more_places_than_allowed():
    path = np.random.default_rng(1).uniform(0, 1000, (300, 2))
    assert len(choose_keys(path, WIDE, most=40)) == 40


def test_calm_keeps_the_ends_and_a_steady_walk():
    walk = np.stack([np.arange(30.0) * 7, np.full(30, 5.0), np.full(30, 80.0)], 1)
    assert np.allclose(calm(walk), walk)
    jumpy = walk + np.random.default_rng(2).normal(0, 4, walk.shape)
    assert np.allclose(calm(jumpy)[[0, -1]], jumpy[[0, -1]]) and np.abs(np.diff(calm(jumpy), axis=0)[:, 1]).mean() < np.abs(np.diff(jumpy, axis=0)[:, 1]).mean() / 2
    assert np.array_equal(calm(walk[:1]), walk[:1])


def test_the_box_keeps_its_distance_and_has_room_for_the_face():
    faces = np.full((40, 3), np.nan)
    for index in range(5, 35):
        faces[index] = [400 + 10 * index, 500, 100]
    faces[12:15] = np.nan
    made = box_places(faces, 100, 110, (540, 480), 0.4, 1920, 1080)  # 40 to the right of the face, and 20 higher
    assert (made["from"], made["to"], made["size"], made["fits"]) == (105, 134, 0.4, True) and made["keys"] == {"105": [490, 480], "134": [780, 480]}
    small = box_places(faces, 100, 110, (540, 480), 0.05, 1920, 1080)
    assert small["size"] == 0.15 and abs(small["keys"]["105"][0] - 450) < 60  # 1.6 faces high, and the face stays inside
    wide = box_places(np.array([[400.0, 300, 500]]), 0, 0, (400, 300), 0.05, 1920, 800)
    assert wide["size"] == 0.75 and wide["keys"] == {"0": [711, 400]}  # as large as it can be, and within the picture
    assert not box_places(np.array([[360.0, 560, 600]]), 0, 0, (360, 500), 0.5, 720, 1280)["fits"]
    eyes = box_places(np.array([[360.0, 560, 600]] * 2), 0, 0, (360, 480), 0.5, 720, 1280)
    assert eyes["keys"]["0"] == [360, 480]  # the face is larger than the box, which stays where it was put


class Film:
    """Faces by frame, instead of pictures: the networks find what stands here."""

    def __init__(self, *people):
        self.people = people  # each: frame -> x or None

    def read(self, start, count):
        return list(range(start, start + count))

    def seen(self, frame):
        return [at(person(frame)) for person in self.people if person(frame) is not None]

    def points(self, frame, area):
        near = min(self.seen(frame), key=lambda points: abs(box.middle(points)[0] - area[0]), default=None)
        return (near, 1.0) if near is not None and abs(box.middle(near)[0] - area[0]) < 30 else (at(area[0]), 0.0)

    def around(self, points):
        return (*box.middle(points), 75.0, 0.0)

    def _find(self, frame, x, y, side, least):
        return [(*box.middle(points), 75.0, 0.0, 1.0) for points in self.seen(frame) if abs(box.middle(points)[0] - x) < side / 2]


def followed(film, start, end, first):
    places = {}
    why = one_way(film, film.read, start, end, first, lambda frame, points: places.__setitem__(frame, box.middle(points)[0]), lambda: None)
    return why, places


def test_it_goes_on_over_a_short_gap_and_ends_at_a_long_one():
    gaps = lambda *hidden: Film(lambda frame: None if any(a <= frame < b for a, b in hidden) else 100 + 3 * frame)
    for begin in (20, 44, 47, 48, 49):  # also over the border of two blocks
        why, places = followed(gaps((begin, begin + GAP)), 0, 120, at(100))
        assert why is None and set(range(1, 121)) - set(places) == set(range(begin, begin + GAP)), begin
        assert all(x == 100 + 3 * frame for frame, x in places.items())
        why, places = followed(gaps((begin, begin + GAP + 1)), 0, 120, at(100))
        assert why == "gone" and max(places) == begin - 1
    assert followed(gaps((0, 30)), 90, 0, at(370))[0] == "gone"
    why, places = followed(gaps((116, 121)), 0, 120, at(100))
    assert why is None and max(places) == 115  # the last few pictures


def test_it_ends_where_somebody_else_takes_over():
    mine, other = (lambda frame: None if 60 < frame < 64 else 100 + 5 * frame), lambda frame: 700 - 5 * frame
    film = Film(mine, other)
    for begin, end, x in ((0, 119, 100), (119, 0, 695)):
        why, places = followed(film, begin, end, at(x))
        assert all(abs(place - (100 + 5 * frame)) < 40 for frame, place in places.items()), "it went over to the other one"
    # somebody stands where the face was last seen
    stands = Film(lambda frame: 100 + 5 * frame if frame < 40 else None, lambda frame: 330)
    why, places = followed(stands, 0, 119, at(100))
    assert why in ("near", "gone") and max(places) <= 40


def test_only_sure_faces_count_each_once_and_from_left_to_right():
    class Reader:
        def find(self, picture, closer):
            assert closer > 1
            return [(x, 100, 60.0, 0.0, 0.9) for x in (700, 200, 210, 450)]

        def points(self, picture, area):
            return at(area[0]), 0.2 if area[0] == 450 else 0.9  # something that only looks like one
    assert all_faces(Reader(), None) == [(200, 100, 40), (700, 100, 40)]  # the width of the face, not of the place that was looked at


def test_the_faces_of_the_frame_that_was_asked_for(work, video, tmp_path, monkeypatch):
    monkeypatch.setattr(box, "find_faces", lambda picture: number_of(picture))
    source = video()
    assert [work.faces(source, frame) for frame in (0, 17, 29)] == [0, 17, 29]
    picture = media.save_image(np.zeros((90, 160, 3), np.uint8), tmp_path / "one.png")
    assert work.faces(picture, 0) == 0
    for path, frame, words in ((source, 30, "It has 30"), (source, -1, "not in the video"), (picture, 1, "only one frame"), (str(tmp_path / "gone.mp4"), 0, "not there any more")):
        with pytest.raises(UserError, match=words):
            work.faces(path, frame)
