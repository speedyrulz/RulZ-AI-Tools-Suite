"""Real skin itself, checked on drawn faces: it needs torch and scipy, which come with WanGP. test_skin.py runs these where both are
installed, and real_wangp.py with WanGP's own packages on Windows. Without pytest, which WanGP does not have."""
import subprocess

import numpy as np

from pictures import face
from upscaler import media, skin
from upscaler.errors import UserError
from upscaler.skin import box
from upscaler.work import Work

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


def walking(target, *people, count=70, width=960, height=540, fps=24):
    """Drawn faces that walk about. people: (where the middle is on a frame, whether it is seen there), the one in front last."""
    drawn, wall = face(280, 320, (140, 150), 0.7), np.full((height, width, 3), (150, 140, 120), np.uint8)
    with media.Writer(str(target), width, height, fps, crf=6) as writer:
        for index in range(count):
            picture = wall.copy()
            for where, seen in people:
                if seen(index):
                    x, y = (round(number) for number in where(index))
                    picture[y - 110:y + 110, x - 95:x + 95] = drawn[40:260, 45:235]
            writer.write(picture)
    return str(target)


def furthest(places, where, width=960):
    """How far the box is from the middle of the face at most, in shares of the box."""
    frames = np.arange(places["from"], places["to"] + 1)
    keys = sorted(map(int, places["keys"]))
    wide = places["size"] * width
    glide = np.stack([np.interp(frames, keys, [places["keys"][str(key)][axis] for key in keys]) for axis in (0, 1)], 1)
    return (np.abs(glide - [where(frame) for frame in frames]) / [wide, wide * 9 / 16]).max()


def a_box_goes_with_a_face(folder):
    """Through the whole shot in both directions, from a file whose frames have to be counted too. It ends where the face is hidden
    for long, and where two faces cross, instead of going over to somebody else."""
    always = lambda index: True
    there = lambda index: (480 + 300 * np.sin(index / 11), 270 + 40 * np.sin(index / 7))
    source = walking(folder / "walk.mp4", (there, always))
    temp = str(folder / "temp.mp4")
    told = []
    files = [source, str(folder / "walk.avi")]
    assert media.run(["-i", source, "-c", "copy", files[1]])[0]
    for file in files:
        clip = media.probe(file)
        places = box.follow_box(clip, (0, 70), 30, there(30), 0.3, temp, told.append)
        assert (places["from"], places["to"], places["ends"]) == (0, 69, [None, None]), places
        assert 4 < len(places["keys"]) < 60 and furthest(places, there) < 0.2, (len(places["keys"]), furthest(places, there))
        assert not list(folder.glob("temp*")) and 0.9 < max(told) < 1.001
    # Larger than the pictures that are looked at, so the places have to come back in the video's own dots.
    large = walking(folder / "large.mp4", (lambda index: (900 + 12 * index, 620), always), count=30, width=1920, height=1080)
    places = box.follow_box(media.probe(large), (0, 30), 10, (1020, 620), 0.2, temp)
    assert (places["from"], places["to"]) == (0, 29) and furthest(places, lambda index: (900 + 12 * index, 620), 1920) < 0.2, places
    # A box that is much smaller than the face, or much larger, as it is when it was just added.
    close = str(folder / "close.mp4")
    with media.Writer(close, 720, 1280, 24, crf=8) as writer:
        for index in range(3):
            writer.write(face(720, 1280, (360, 560), 2.2))
    for centre, size in (((360, 560), 0.2), ((360, 560), 0.5)):
        places = box.follow_box(media.probe(close), (0, 3), 1, centre, size, temp)
        assert places["size"] == 1 and not places["fits"], places
    assert box.follow_box(media.probe(source), (0, 70), 30, (480, 270), 1, temp)["fits"]
    shot = box.follow_box(media.probe(source), (20, 40), 30, there(30), 0.3, temp)
    assert (shot["from"], shot["to"]) == (20, 39) and {"20", "39"} <= set(shot["keys"]), "it left its shot"
    right, left = (lambda index: (150 + 8 * index, 280)), (lambda index: (810 - 8 * index, 270))
    hidden = media.probe(walking(folder / "hidden.mp4", (right, lambda index: not 20 <= index < 24 and not 40 <= index < 55)))
    places = box.follow_box(hidden, (0, 70), 5, right(5), 0.4, temp)
    assert (places["from"], places["to"], places["ends"]) == (0, 39, [None, "gone"]), places
    assert box.follow_box(hidden, (0, 70), 65, right(65), 0.4, temp)["ends"] == ["gone", None]
    crossing = media.probe(walking(folder / "cross.mp4", (right, always), (left, always), count=80))
    places = box.follow_box(crossing, (0, 80), 5, right(5), 0.4, temp)
    assert places["ends"][1] in ("near", "gone") and places["to"] < 50 and furthest(places, right) < 0.25, places
    for centre, size in (((300, 480), 0.1), ((900, 60), 0.05)):
        try:
            box.follow_box(media.probe(source), (0, 70), 30, centre, size, temp)
        except UserError as error:
            assert "No face was found" in str(error)
        else:
            raise AssertionError("a box without a face was followed")


def every_face_of_a_picture_is_named(folder):
    """From left to right, with its own width and in the file's own dots: small ones, in a picture that is shrunk first, and in a video."""
    work = Work(folder / "looks")
    picture = face(2560, 1440, (1900, 600), 0.6)
    picture[500:1000, 300:800] = face(500, 500, (250, 200), 0.3)
    found = work.faces(media.save_image(picture, folder / "two.png"), 0)
    assert len(found) == 2 and [set(one) for one in found] == [{"x", "y", "size"}] * 2, found
    for one, (x, y, wide) in zip(found, ((550, 700, 63), (1900, 600, 126))):  # the drawn face is 210 wide
        assert abs(one["x"] - x) < wide * 0.1 and abs(one["y"] - y) < wide * 0.2 and abs(one["size"] - wide) < wide * 0.15, found
    assert work.faces(media.save_image(np.full((480, 640, 3), 90, np.uint8), folder / "none.png"), 0) == []
    source = face_video(folder / "named.mp4", count=40)
    for frame in (0, 39):
        one, = work.faces(source, frame)
        assert abs(one["x"] - 300 - frame) < 8 and abs(one["size"] - 210) < 25, one
