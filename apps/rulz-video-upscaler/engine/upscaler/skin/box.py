"""A box that goes with a face. The answer is ordinary places of a box on some frames, as a person would set them by hand.

Nobody is recognized here: a face is only followed from one picture to the next, and who it is stays unknown. Where the face is out
of sight for more than a moment, or where somebody else may have taken its place, following ends and the person decides.

Needs numpy and cv2, and scipy through follow.py, which is therefore loaded late."""
import os

import numpy as np

from .. import media
from ..errors import UserError

LONG = 1280         # the longest side of the pictures that are looked at
BLOCK = 48          # pictures in memory at once (each takes up to 3 MB)
GAP = 8             # pictures a face may be hidden, by a hand for example
ROOM = 1.6          # the height of the box in faces: 90% of the new picture is still there at the chin (refine/areas.py, soft_mask)
FACE = 1.15  # a whole head, hair and chin, against the height that is measured
EDGE = .15          # of the height of the box: where that soft edge is
APART = .35         # of a face: two places further apart than this are two faces
CALM = 1.5          # pictures over which small jumps are smoothed
OFF = (.02, .03, .05, .1)  # how far the glide may be off, in shares of the box
MOST_KEYS = 2000


# ---- one face, picture after picture ----

def middle(points):
    return (points[:468, :2].min(0) + points[:468, :2].max(0)) / 2


def height(points):
    return float(np.ptp(points[:468, 1]))


def faces_near(reader, picture, at, side):
    """The faces in a square of the picture."""
    for area in reader._find(picture, at[0], at[1], side, .5):
        points, sure = reader.points(picture, area[:4])
        if sure > .5:
            yield points


def face_in(reader, picture, at, width):
    """The face in a box: the one next to its middle. None: there is none. The network only finds a face that fills a good part of a
    square, so a box that is much smaller or larger than the face takes more looks."""
    half = np.array([width / 2, width * 9 / 32])

    def nearest(places):
        found = [points for place, side in places for points in faces_near(reader, picture, place, side)]
        # its middle in the box, or the middle of the box on a face that is larger
        inside = [points for points in found if (np.abs(middle(points) - at) <= np.maximum(half, height(points) * np.array([.35, .45]))).all()]
        return min(inside, key=lambda points: np.linalg.norm(middle(points) - at), default=None)

    def tiles(side):
        across, down = (max(int(np.ceil(2 * length / side * 1.5)), 1) for length in half)
        return [(at + [x, y], side) for y in np.linspace(-half[1], half[1], down) for x in np.linspace(-half[0], half[0], across)]
    larger = [width * times for times in (2.5, 4, 6.3, 10, 16) if width * times < 1.6 * max(picture.shape[:2])]
    for places in ([(at, width * times) for times in (1, 1.6, .6)], [(at, side) for side in larger], tiles(width / 3), tiles(width / 8)):
        found = nearest(places)
        if found is not None:
            return found
    return None


def next_face(reader, picture, last, speed, lost):
    """The same face in the next picture, or None. Small steps are read at once; after a jump it is looked for around there."""
    to, tall = middle(last) + speed, height(last)
    if not lost:
        area = reader.around(last)
        points, sure = reader.points(picture, (area[0] + speed[0], area[1] + speed[1], *area[2:]))
        if sure > .5 and np.linalg.norm(middle(points) - to) < .4 * tall and .7 < height(points) / tall < 1.4:
            return points
    for side in (3.5, 7):
        near = [points for points in faces_near(reader, picture, to, side * tall) if .6 < height(points) / tall < 1.6]
        if near:
            return min(near, key=lambda points: np.linalg.norm(middle(points) - to))
    return None


def chase(reader, pictures, first, speed, check):
    """-> (the face in every picture or None, the speed at the last one it was seen in). The first picture shows `first`."""
    found, last, lost, kept = [first], first, 0, speed
    for picture in pictures[1:]:
        check()
        points = next_face(reader, picture, last, speed, lost) if lost <= GAP else None
        found.append(points)
        if points is None:
            lost, speed = lost + 1, speed * .8
        else:
            speed = np.zeros(2) if lost else middle(points) - middle(last)
            last, lost, kept = points, 0, speed
    return found, kept


def parting(there, back):
    """Where the way there and the way back part: on one side of it they follow two different people. None: nowhere."""
    for index in range(len(there) - 1, -1, -1):
        if there[index] is not None and back[index] is not None and np.linalg.norm(middle(there[index]) - middle(back[index])) > APART * height(there[index]):
            return index
    return None


def one_way(reader, read, start, end, first, put, check):
    """Follow `first` from frame `start` to frame `end`, which may lie before it. -> why it ended earlier: "gone", "near" or None"""
    step, at, speed = 1 if end >= start else -1, start, np.zeros(2)
    while at != end:
        to = at + step * min(BLOCK, abs(end - at))
        pictures = read(min(at, to), abs(to - at) + 1)[::step]
        found, speed = chase(reader, pictures, first, speed, check)
        last = max(index for index, points in enumerate(found) if points is not None)
        # Two faces that cross look the same from picture to picture. Followed back from the end, the other one leads elsewhere.
        back, _ = chase(reader, pictures[last::-1], found[last], np.zeros(2), check)
        part = parting(found[:last + 1], back[::-1])
        if part is not None:
            last = part
        for index in range(1, last + 1):
            if found[index] is not None:
                put(at + step * index, found[index])
        if part is not None:
            return "near"
        if last + GAP < len(found) - 1:
            return "gone"
        at, first = at + step * last, found[last]
        if last < len(found) - 1 and to == end:
            return None  # hidden in the last few pictures: the box stays where it is
    return None


# ---- the places of the box ----

def calm(path):
    """Without the small jumps. The ends stay: the path goes on beyond them as in a mirror."""
    reach = min(int(CALM * 4), len(path) - 1)
    if reach < 1:
        return path
    weight = np.exp(-.5 * (np.arange(-reach, reach + 1) / CALM) ** 2)
    longer = np.concatenate([2 * path[0] - path[reach:0:-1], path, 2 * path[-1] - path[-2:-reach - 2:-1]])
    return np.stack([np.convolve(column, weight / weight.sum(), "valid") for column in longer.T], 1)


def glide(keys, path):
    """The path that straight lines between these places make."""
    return np.stack([np.interp(np.arange(len(path)), keys, column[keys]) for column in path.T], 1)


def choose_keys(path, box, most=MOST_KEYS):
    """The frames whose places are enough: one more where the glide is worst, until it is hardly off. box: its width and height."""
    keys = [0, len(path) - 1] if len(path) > 1 else [0]
    for off in OFF:
        while True:
            wrong = (np.abs(glide(keys, path) - path) / box).max(1)
            if wrong.max() <= off:
                return keys
            if len(keys) >= most:
                break
            keys = sorted([*keys, int(wrong.argmax())])
    return keys


def box_places(faces, start, frame, centre, size, width, tall):
    """faces: x, y and height on every frame from `start` on (not a number: not seen), all in dots of the video. -> the answer's places"""
    seen = np.flatnonzero(~np.isnan(faces[:, 0]))
    first, last = int(seen[0]), int(seen[-1])
    full = np.stack([np.interp(np.arange(first, last + 1), seen, column[seen]) for column in faces.T], 1)
    big, most = float(np.percentile(faces[seen, 2], 95)), min(1, tall * 16 / 9 / width)
    needed = np.ceil(big * ROOM * 16 / 9 / width * 100) / 100
    size = min(max(size, needed), np.ceil(most * 100) / 100)
    box = min(size, most) * width * np.array([1, 9 / 16])
    # The box keeps its distance from the face, by the face's size, as long as the face stays within the soft edge, or the box within a
    # face that is larger than it.
    here = faces[frame - start]
    room = np.abs(box / 2 - EDGE * box[1] - big * np.array([.45, .5])) / big
    path = calm(full)
    path = path[:, :2] + np.clip((np.asarray(centre) - here[:2]) / here[2], -room, room) * path[:, 2:]
    path = np.clip(path, box / 2, np.maximum(np.array([width, tall]) - box / 2, box / 2))
    keys = choose_keys(path, box)
    return {"keys": {str(start + first + key): [int(number) for number in np.rint(path[key])] for key in keys}, "size": round(float(size), 4),
            "from": start + first, "to": start + last, "fits": bool(big * FACE <= box[1])}


# ---- the faces of one picture, for a box that is still to be made ----

def all_faces(reader, picture):
    """-> [(x, y, width)] of every face in a picture (RGB), from left to right. The finder alone also points at things that look like a
    face, so each place counts only when the points are sure of one too."""
    found = []
    for area in reader.find(picture, closer=2):  # small ones as well: a box is mostly for those
        points, sure = reader.points(picture, area[:4])
        # The middle and the width as the points have them: a looked-at square is 1.5 times the face.
        spot, wide = middle(points), float(np.ptp(points[:468, 0]))
        if sure > .5 and all(np.linalg.norm(spot - other[:2]) > APART * max(wide, other[2]) for other in found):
            found.append((*spot, wide))
    return sorted(found)


def find_faces(picture):
    """Where the faces of one picture (RGB) are, in its own dots."""
    from . import follow
    tall, wide = picture.shape[:2]
    share = min(1, LONG / max(wide, tall))
    width, height = (max(round(side * share), 2) for side in (wide, tall))
    with follow.few_threads():
        found = all_faces(follow.Reader.get(), np.ascontiguousarray(media.resize(picture, width, height)))
    return [{"x": round(x * wide / width), "y": round(y * tall / height), "size": round(size * wide / width)} for x, y, size in found]


# ---- all of it ----

def follow_box(clip, shot, frame, centre, size, temp, say=lambda share: None, check=lambda: None):
    """Where a box has to be so that it goes with the face that is in it on this frame. centre: in dots of the video; size: share
    of its width; temp: a file that may be made for it. -> {"keys", "size", "from", "to", "fits", "ends": [why before, why after]}"""
    from . import follow
    start, end = shot
    share = min(1, LONG / max(clip.width, clip.height))
    width, tall = (max(round(side * share / 2) * 2, 2) for side in (clip.width, clip.height))
    scale = np.array([clip.width / width, clip.height / tall])
    faces, done = np.full((end - start, 3), np.nan), 0
    copied = not media.finds_frames(clip) and end - start > 1
    read = lambda at, count: list(media.small_frames(clip, width, tall, at, count))
    reader = follow.Reader.get()
    with follow.few_threads():
        try:
            first = face_in(reader, media.resize(media.few_frames(clip, frame, 1, check)[0], width, tall), np.asarray(centre) / scale, size * width)
            if first is None:
                raise UserError("No face was found in this box. Choose a frame where the face is seen well, and put the box over it.")
            if copied:
                # Here each block would count all frames before it, so the shot becomes a small video of its own.
                with media.Writer(temp, width, tall, clip.fps, crf=10, preset="veryfast") as writer:
                    for index, picture in enumerate(media.small_frames(clip, width, tall, start, end - start, check=check)):
                        writer.write(picture[..., ::-1])
                        say(.3 * index / (end - start))
                small = media.probe(temp)
                read = lambda at, count: list(media.small_frames(small, width, tall, at - start, count))

            def put(at, points):
                nonlocal done
                faces[at - start] = [*(middle(points) * scale), height(points) * scale[1]]
                done += 1
                say((.3 if copied else 0) + (.7 if copied else 1) * done / (end - start))
            put(frame, first)
            ends = [one_way(reader, read, frame, to, first, put, check) for to in (start, end - 1)]
        finally:
            if os.path.isfile(temp):
                os.remove(temp)
    return {**box_places(faces, start, frame, centre, size, clip.width, clip.height), "ends": ends}
