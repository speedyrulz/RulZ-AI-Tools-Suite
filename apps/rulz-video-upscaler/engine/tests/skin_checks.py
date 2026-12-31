"""Real skin itself, checked on drawn faces: it needs torch and scipy, which come with WanGP. test_skin.py runs these where both are
installed, and real_wangp.py with WanGP's own packages on Windows. Without pytest, which WanGP does not have."""
import subprocess

import numpy as np

from pictures import face
from upscaler import media, skin

PORES = {"sharp": 0, "strength": 1}  # nothing but the scan


def face_video(target, count=24, fps=24, width=640, height=480):
    """The drawn face, which goes slowly to the right."""
    with media.Writer(str(target), width, height, fps, crf=4) as writer:
        for index in range(count):
            writer.write(face(width, height, (300 + index, 235)))
    return str(target)


def raw(path):
    """The numbers in a file: the light on top, the two colours below."""
    clip = media.probe(path)
    reader = media.start(["-nostdin", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
    data = reader.communicate()[0]
    media.ended(reader)
    return np.frombuffer(data, np.uint8).reshape(-1, clip.height * 3 // 2, clip.width)


def laid_on(clip, tracks, how, start=0, count=None, end=None):
    """What would be written into the file: the pictures as numbers."""
    kept = []

    class Keep:
        count = 0

        def __init__(self, *args, **facts):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *error):
            return None

        def write(self, picture):
            kept.append(picture)
            self.count += 1
    usual, media.Writer = media.Writer, Keep
    try:
        skin.lay_on(clip, "none", clip.tags, skin.mix_of(skin.read(how)), [(0, end or clip.frames, track) for track in tracks], start, count or clip.frames)
    finally:
        media.Writer = usual
    return np.stack(kept).astype(int)


def only_on_the_face(folder, height=478):
    """The skin is seen on the cheeks, and the eyes, the lips, the hair and the rest stay as they are. 478: a height that leaves half a row of colours."""
    source = face_video(folder / "face.mp4", height=height)
    clip = media.probe(source)
    found = skin.follow_shot(clip, 0, 24, clip.tags, folder / "kept" / "a")
    assert len(found) == 1 and (found[0].start, found[0].n) == (0, 24)
    track = found[0].load()
    left, right = skin.spot(track, 0), skin.spot(track, 23)
    assert np.allclose((right - left)[[0, 2]], 23, atol=4) and 180 < left[2] - left[0] < 240, "it does not follow"
    again = skin.follow_shot(clip, 0, 24, clip.tags, folder / "kept" / "a")
    assert np.array_equal(again[0].load().P, track.P)
    before = raw(source).astype(int)
    full = np.abs(laid_on(clip, found, {**PORES, "freckles": 1}) - before)
    light = full[:, :height]
    assert len(full) == 24 and full[:, height:].any()
    assert not light[:, :60].any() and not light[:, 450:].any() and not light[:, :, :150].any() and not light[:, :, 500:].any(), "changed beside the face"
    pores = laid_on(clip, found, PORES)
    change = np.abs(pores - before)[:, :height]
    part = lambda index, x, y, wide, high: change[index, 235 + y - high:235 + y + high, 300 + index + x - wide:300 + index + x + wide].mean()
    for index in (0, 23):
        cheek = part(index, -55, 25, 15, 15)
        assert cheek > 1, f"no pores on the cheek: {cheek:.2f}"
        for name, *place in (("eye", -42, -26, 8, 5), ("lips", 0, 74, 24, 5), ("hair", 0, -165, 40, 10)):
            assert part(index, *place) < min(cheek / 5, 0.5), f"skin on the {name}: {part(index, *place):.2f}, cheek {cheek:.2f}"
    weaker = np.abs(laid_on(clip, found, {**PORES, "strength": 0.3}, count=1) - before[:1])[0, 245:275, 230:260].mean()
    assert 0.1 < weaker < change[0, 245:275, 230:260].mean() * 0.7, "the slider for the pores does not count"
    other = laid_on(clip, found, {**PORES, "who": "man-64"}, count=1)
    assert np.abs(other - pores[:1])[0, 245:275, 230:260].mean() > 0.5, "two people have the same skin"


def on_a_picture(folder=None):
    """Up to the last row and column of a picture with odd sides."""
    picture = face(960, 720, (480, 350), 1.5)
    made, faces = skin.on_picture(picture, skin.read({**PORES, "freckles": 1}))
    changed = np.abs(made.astype(int) - picture)
    assert faces == 1 and changed[250:500, 400:560].mean() > 0.5 and not changed[:, :200].any() and not changed[:60].any()
    cut = picture[:501, :571]
    changed = np.abs(skin.on_picture(cut, skin.read(PORES))[0].astype(int) - cut)
    assert changed[250:480, -1].mean() > 0.3 and changed[-1, 400:480].mean() > 0.3, "the edge stayed as it was"
    assert skin.on_picture(np.full((480, 640, 3), 90, np.uint8), skin.read(PORES))[1] == 0


def small_faces_in_large_pictures(folder=None):
    """A face counts by its height in dots, however large the picture is."""
    for width, height in ((1920, 1080), (3840, 2160)):
        picture = face(width, height, (width * 0.6, height * 0.55), 0.5)
        assert len(skin._faces_in([picture[..., ::-1]])) == 1, f"not found in {width} x {height}"
        assert not skin._faces_in([face(width, height, (width * 0.6, height * 0.55), 0.25)[..., ::-1]])
