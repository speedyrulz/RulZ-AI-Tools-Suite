"""Staying true to the clip: the model's detail stays where it shows what the clip shows, and the clip where it does not."""
import cv2
import numpy as np
import pytest

from upscaler import media
from upscaler.refine import areas, faithful

W, H = 960, 544


def blurred(picture, sigma):
    return cv2.GaussianBlur(picture, (0, 0), sigma)


def subject(shift=0):
    """Shapes of a few sizes on a soft ground, with fine grain that a clip of a third of the size cannot hold."""
    rng = np.random.default_rng(4)
    ground = cv2.resize(rng.integers(60, 190, (5, 8, 3), dtype=np.uint8), (W, H), interpolation=cv2.INTER_CUBIC)
    for _ in range(60):
        x, y, r = int(rng.integers(0, W)), int(rng.integers(0, H)), int(rng.integers(12, 40))
        cv2.circle(ground, (x + shift, y), r, [int(c) for c in rng.integers(0, 255, 3)], -1, cv2.LINE_AA)
    fine = np.random.default_rng(5).normal(0, 12, (H, W, 1))
    return (ground + fine).clip(0, 255).astype(np.uint8)


def smaller(picture, width=320, height=180):
    return cv2.resize(picture, (width, height), interpolation=cv2.INTER_AREA)


def smeared(picture, x=600, y=250, size=130):
    """The model lost what was there: the place is only a mean colour with other shapes in it."""
    out = picture.copy()
    part = out[y - size:y + size, x - size:x + size]
    part[:] = cv2.flip(blurred(part, 9), -1)
    return out


def apart(a, b, where=np.s_[:]):
    return np.abs(a[where].astype(float) - b[where]).mean()


INSIDE, OUTSIDE = np.s_[180:320, 530:670], np.s_[40:500, 40:380]


def test_what_agrees_keeps_the_models_detail():
    truth = subject()
    out, share = faithful.picture(truth, smaller(truth))
    enlarged = media.resize(smaller(truth), W, H)
    assert share < 0.01
    assert apart(out, truth) < 1.5 < 5 < apart(enlarged, truth)


def test_a_broken_place_shows_the_clip_again():
    truth = subject()
    clip, made = smaller(truth), smeared(truth)
    out, share = faithful.picture(made, clip)
    enlarged = media.resize(clip, W, H)
    assert 0.05 < share < 0.4
    assert apart(made, truth, INSIDE) > 20
    assert apart(out, enlarged, INSIDE) < 1.5
    assert apart(out, truth, OUTSIDE) < 1.5  # and the detail beside it stays


def test_the_coarse_picture_is_the_clips_everywhere():
    """Also where the model only shifted the light a little, which makes a film pulse."""
    truth = subject()
    clip, made = smaller(truth), (truth * 0.94 + 4).round().astype(np.uint8)
    out, share = faithful.picture(made, clip)
    assert share < 0.02 and apart(smaller(made), clip) > 3
    assert apart(smaller(out), clip) < 0.6


@pytest.mark.parametrize("width, height", [(W, H), (1920, 1088), (1366, 768)])
def test_a_clip_that_is_as_large_as_the_result_does_not_undo_the_model(width, height):
    """A soft clip that is made sharper at its own size, or made smaller."""
    truth = subject()
    clip = media.resize(blurred(truth, 1.2), width, height)
    out, share = faithful.picture(truth, clip)
    fine = lambda picture: (picture.astype(np.float32) - blurred(picture, 1.0)).std()
    assert share < 0.05
    assert fine(out) > 0.85 * fine(truth) > 2 * fine(media.resize(clip, W, H))


def test_every_frame_of_a_film_comes_back_in_its_place():
    truth = subject()
    for count in (1, 2, 4, 5, 9, 14):
        def pairs():
            for index in range(count):
                yield np.full((90, 160, 3), 10 * index + 20, np.uint8), np.full((40, 70, 3), 10 * index + 20, np.uint8)
        out = list(faithful.film(pairs()))
        assert [int(frame.mean().round()) for frame, _ in out] == [10 * index + 20 for index in range(count)]
        assert max(share for _, share in out) == 0
    assert list(faithful.film(iter(()))) == []
    one = next(faithful.film(iter([(truth, smaller(truth))])))
    assert np.array_equal(one[0], faithful.picture(truth, smaller(truth))[0])


def test_a_broken_place_comes_and_goes_softly():
    truth = subject()
    clip, bad = smaller(truth), smeared(truth)
    shares = [share for _, share in faithful.film((bad if index == 10 else truth, clip) for index in range(21))]
    assert shares[10] == max(shares) > 0.05 and max(shares[:5] + shares[16:]) < 0.005
    steps = np.abs(np.diff(shares))
    assert steps.max() < 0.6 * max(shares) and shares[8:13] == pytest.approx(shares[8:13][::-1], abs=1e-3)


def test_a_film_is_read_only_a_few_frames_ahead():
    truth = subject()
    clip, read = smaller(truth), []

    def pairs():
        for index in range(12):
            read.append(index)
            yield truth, clip
    film = faithful.film(pairs())
    for index in range(12):
        next(film)
        assert len(read) == min(index + faithful.REACH + faithful.FADE + 1, 12)


def test_a_clip_with_boxes_stays_true(tmp_path):
    truth = subject()
    clip_file, base_file, piece_file = (str(tmp_path / f"{name}.mp4") for name in ("clip", "base", "piece"))
    with media.Writer(clip_file, 320, 180, 24, crf=4) as writer:
        for _ in range(12):
            writer.write(smaller(truth))
    with media.Writer(base_file, W, H, 24, crf=4) as writer:
        for _ in range(12):
            writer.write(truth)
    with media.Writer(piece_file, 1024, 576, 24, crf=4) as writer:
        for _ in range(12):
            writer.write(np.full((576, 1024, 3), 255, np.uint8))
    clip, base = media.probe(clip_file), media.probe(base_file)
    box, shares = (120, 45, 96, 54), []
    plain = areas.paste_back(clip, base, [(box, media.probe(piece_file))], str(tmp_path / "plain.mp4"))
    true = areas.paste_back(clip, base, [(box, media.probe(piece_file))], str(tmp_path / "true.mp4"), on_kept=shares.append)
    middle = np.s_[190:240, 460:540]
    first, second = (list(media.frames_of(media.probe(file))) for file in (plain, true))
    assert len(first) == len(second) == len(shares) == 12
    assert first[6][middle].min() > 245
    assert apart(second[6], media.resize(smaller(truth), W, H), middle) < 3 and 0.03 < np.mean(shares) < 0.4
