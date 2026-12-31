"""Real skin: the scanned skin of a real person, laid on a face that is already there. Nothing is drawn by an AI: the person
stays the same person, and outside the face not one dot changes. The face is followed once per shot (follow.py), then every
picture gets the skin (lay.py). Runs on the processor and downloads nothing.

From Morpho's skin.py (crisalida-studio, MIT, see THIRD_PARTY_NOTICES.md), changed for this app. The scans are from HSRD-100
(CC BY 4.0): the credit in face/skins/CREDITS.md and CREDIT below have to stay with them.

Importing this file needs no torch and no scipy: both are only loaded once there is a face to work on."""
import json
import os
import shutil
import threading
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .. import media
from ..errors import UserError

CREDIT = "Skin from HSRD-100, 100 High-Quality 3D Human Scans (Digital Reality Lab), CC BY 4.0"
COMMENT = f"Real skin on faces with RulZ Video Upscaler. {CREDIT}"
HDR_WORDS = "Real skin works on normal videos, and this one is HDR."
NO_FACE = "Real skin found no face that is big enough, so nothing was changed. A face needs to be at least 90 pixels high in the finished picture and must not be turned fully to the side."
KEEP = 40  # followed shots of earlier jobs that stay on the disk
PAINTERS = 2  # pictures worked on at once
AHEAD = 12
AROUND = 4  # pictures before and after a still one, for the light and the position
SEEN = 1.6  # Pores at 100 % have to be seen in the whole picture, at normal size, while the film plays

# What looked right for each scan at 100 %. bumps, colour, pores: how strong this scan has to be made, so that 100 % looks equally strong
# for everybody. white: from how pale a face on there is no extra shine. brow: how much finer the forehead is. folds: the scan has the big
# lines of its own face in it, so they stay in place when the pores change size.
PEOPLE = OrderedDict([
    ("woman-21", {"bumps": 3.60, "colour": 1.10, "pores": .50, "shine": .30, "white": .42, "brow": .30}),
    ("woman-22", {"bumps": 2.70, "colour": .60, "pores": .25, "shine": .30, "white": .42, "brow": .30}),
    ("woman-23", {"bumps": 2.50, "colour": 1.20, "pores": .40, "shine": .30, "white": .42, "brow": .30}),
    ("man-24", {"bumps": 1.80, "colour": .90, "pores": .22, "shine": .30, "white": .42, "brow": .30}),
    ("person-25", {"bumps": 2.60, "colour": 1.10, "pores": .42, "shine": .30, "white": .42, "brow": .30}),
    ("woman-41", {"bumps": 1.80, "colour": .80, "pores": .17, "shine": .26, "white": .38, "brow": .18}),
    ("man-50", {"bumps": 2.00, "colour": .90, "pores": .45, "shine": .36, "white": .52, "brow": .40}),
    ("woman-60", {"bumps": 1.60, "colour": .80, "pores": .30, "shine": .34, "white": .45, "brow": .50, "folds": True}),
    ("man-62", {"bumps": 2.00, "colour": .80, "pores": .30, "shine": .30, "white": .42, "brow": .30}),
    ("man-64", {"bumps": 2.30, "colour": .55, "pores": .24, "shine": .30, "white": .42, "brow": .30}),
])
# sharp: the video's own skin crisper. strength: of the pores. pores: their size.
START = {"who": "woman-41", "sharp": 0.3, "strength": 0.3, "pores": 1.0, "lines": 0.0, "freckles": 0.0, "shine": 1.0, "seed": 0}
MOST_SEED = 9999


# ---- settings ----

def read(given):
    """The `skin` of a start command, checked."""
    try:
        who = given.get("who", START["who"])
        numbers = {key: round(min(max(float(given.get(key, START[key])), 0.0), 2.0), 3) for key in ("sharp", "strength", "pores", "lines", "freckles", "shine")}
        seed = min(max(int(given.get("seed", 0)), 0), MOST_SEED)
        assert all(number == number for number in numbers.values())
    except (AttributeError, TypeError, ValueError, OverflowError, AssertionError):
        raise UserError("The settings for Real skin are not complete. Choose a skin again.") from None
    if not isinstance(who, str) or who not in PEOPLE:
        raise UserError("This skin is not known. Choose another one.")
    return {"who": who, **numbers, "seed": seed}


def mix_of(skin):
    """The scan's own numbers, turned up or down by the sliders. Every slider moves only its own thing. None: nothing would change."""
    if skin["sharp"] <= 0 and skin["strength"] <= 0 and skin["lines"] <= 0 and skin["freckles"] <= 0 and skin["shine"] <= 1:
        return None
    own, strength, size = PEOPLE[skin["who"]], skin["strength"], skin["pores"]
    seen = SEEN * (strength if strength < 1 else 1 + 1.1 * (strength - 1))  # the top is much stronger, and still skin and not leather
    return {"skin": skin["who"], "seed": skin["seed"], "bumps": own["bumps"] * seen, "pores": own["pores"] * seen, "colour": own["colour"] * min(seen, 1.2),
            "sharp": skin["sharp"], "lines": skin["lines"], "freckles": skin["freckles"], "seen": seen, "shine": own["shine"] * 1.7 * min(skin["shine"], 1.2),
            "white": own["white"], "brow": own["brow"], "folds": own.get("folds", False),
            "size": .45 ** (1 - size) if size < 1 else 1.8 ** (size - 1),  # 0: less than half as wide as scanned, 2: almost twice as wide
            "oil": max(skin["shine"] - 1, 0) * 1.5}  # above 100 % shine also means oily skin


# ---- following, kept so that another skin never follows again ----

def version():
    from . import follow
    return follow.VERSION


class Kept:
    """A followed face on the disk. A film has thousands, so each is only read when its shot gets the skin."""

    def __init__(self, file):
        self.file = file
        self.start, self.n = (int(number) for number in file.stem.split("_")[1:])

    def load(self):
        from . import follow
        return follow.Track.load(self.file)


def follow_shot(clip, start, end, tags, folder, say=lambda share: None, stopped=lambda: False, least=None):
    """The faces in the frames start to end of a video, from the disk or followed now. None: stopped.
    tags: what the colours of the file mean. folder: where they are kept, or None. least: a face lower than this is left out."""
    from . import follow
    if folder is not None and (folder / "done").is_file():
        try:
            os.utime(folder)
            kept = [Kept(file) for file in sorted(folder.glob("*.npz"))]
            for one in kept:
                one.load()
            return kept
        except Exception as error:  # damaged: made anew
            print(f"[engine] a followed face could not be read: {error}")
            shutil.rmtree(folder, ignore_errors=True)

    def pictures(width, height, first, count):
        return media.small_frames(clip, width, height, start + first, count, tags)
    tracks = follow.follow(pictures, clip.width, clip.height, end - start, folder is None, lambda share, words: say(share), stopped,
                           least or follow.SMALLEST)
    if tracks is not None and folder is not None:
        folder.mkdir(parents=True, exist_ok=True)
        for number, track in enumerate(tracks):
            track.save(folder / f"{number}_{track.start}_{track.n}.npz")
        (folder / "done").write_bytes(b"")
        return [Kept(file) for file in sorted(folder.glob("*.npz"))]
    return tracks


def tidy(folder, used):
    """used: the names a job just worked with. They all stay, however many shots it had: the next job may only change the skin."""
    others = sorted((path for path in Path(folder).glob("*") if path.is_dir() and path.name not in used), key=lambda path: path.stat().st_mtime)
    for old in others[:max(len(others) - KEEP, 0)]:
        shutil.rmtree(old, ignore_errors=True)


# ---- a whole video ----

SHARES = {4: (.3, .11), 7: (.212, .087), 9: (.2627, .0593), 10: (.2627, .0593), 1: (.2126, .0722)}  # of red and blue in the light


def lay_on(clip, target, tags, mix, tracks, start, count, say=lambda done: None, check=lambda: None):
    """The skin on `count` frames of a video from `start` on -> a new file without sound, at the video's own speed.
    tracks: [(the frame it counts from, the end of its shot, Track or Kept)]. The numbers in the file are only changed where there is skin."""
    import torch

    from . import follow, lay
    width, height, device = clip.width, clip.height, torch.device("cpu")
    live = {}  # the faces of the shot that is worked on: number -> (the frame it counts from, how many, Layer)

    def ready(first, end, track):
        track = track.load() if isinstance(track, Kept) else track
        ends = np.arange(track.n, dtype=np.float32)  # a face that comes or goes inside the shot gets its skin slowly
        comes = np.clip((ends + 1) / 6, 0, 1) if track.start > 0 else 1
        goes = np.clip((track.n - ends) / 6, 0, 1) if first + track.start + track.n < end else 1
        track.fade = (np.ones(track.n) * comes * goes).astype(np.float32)
        return first + track.start, track.n, lay.Layer(track, device)

    red, blue = SHARES.get(tags[0], (.299, .114))
    green = 1 - red - blue

    def paint(picture, places):
        """Changes only what is under the skin; every other number stays the same."""
        picture = picture.copy()
        y, (u, v) = picture[:height], picture[height:].reshape(2, height // 2, width // 2)
        for layer, index, geometry in places:
            x0, y0, x1, y1 = box = layer.box(index, geometry, width, height)
            if x1 - x0 < 16 or y1 - y0 < 16:
                continue
            put = lambda part: torch.from_numpy(np.ascontiguousarray(part)).float()[None, None]
            fine, coarse = (slice(y0, y1), slice(x0, x1)), (slice(y0 // 2, y1 // 2), slice(x0 // 2, x1 // 2))
            grey = (put(y[fine]) - 16) / 219
            colour = torch.nn.functional.interpolate(torch.cat([put(u[coarse]), put(v[coarse])], 1), scale_factor=2, mode="bilinear", align_corners=False)
            cb, cr = (colour[:, :1] - 128) / 224 * 2 * (1 - blue), (colour[:, 1:] - 128) / 224 * 2 * (1 - red)
            inside = torch.cat([grey + cr, grey - (blue * cb + red * cr) / green, grey + cb], 1).clamp(0, 1)
            more = layer.paint(inside, index, geometry, box, mix) - inside
            lighter = red * more[:, :1] + green * more[:, 1:2] + blue * more[:, 2:]
            bluer, redder = (more[:, 2:] - lighter) / (2 * (1 - blue)), (more[:, :1] - lighter) / (2 * (1 - red))
            colours = torch.nn.functional.avg_pool2d(torch.cat([bluer, redder], 1), 2) * 224
            back = lambda old, change: np.clip(np.rint(old + change.numpy()), 1, 254).astype(np.uint8)
            y[fine] = back(y[fine], lighter[0, 0] * 219)
            u[coarse], v[coarse] = back(u[coarse], colours[0, 0]), back(v[coarse], colours[0, 1])
        return picture

    def places(frame, here):
        return [(layer, frame - first, layer.geometry(frame - first)) for first, _, layer in here]

    def soon(frame):
        for number, (first, end, track) in enumerate(tracks):
            if first + track.start <= frame < first + track.start + track.n:
                live[number] = live.get(number) or ready(first, end, track)
            else:
                live.pop(number, None)
        return pool.submit(places, frame, list(live.values()))

    source = media.yuv_frames(clip, start, count)
    try:
        with media.Writer(target, width, height, clip.fps, yuv=True) as writer, follow.few_threads(), \
                ThreadPoolExecutor(8) as pool, ThreadPoolExecutor(PAINTERS) as hands:
            ahead = deque(soon(start + index) for index in range(min(AHEAD, count)))
            waiting = deque()

            def write():
                writer.write(waiting.popleft().result())
                say(writer.count)
            try:
                for index, picture in enumerate(source):
                    check()
                    place = ahead.popleft()
                    if index + AHEAD < count:
                        ahead.append(soon(start + index + AHEAD))
                    waiting.append(hands.submit(lambda picture=picture, place=place: paint(picture, place.result())))
                    if len(waiting) > PAINTERS + 1:
                        write()
                while waiting:
                    check()
                    write()
            finally:
                for job in (*ahead, *waiting):
                    job.cancel()
    finally:
        source.close()
        lay.forget()
    return str(target)


# ---- one picture ----

def _one(track, index, picture, mix, larger=1.0):
    """picture: height x width x 3, RGB, 0 to 1. It is changed. larger: how much larger it is than the one the face was followed in."""
    import torch

    from . import lay
    before = track.win
    try:
        track.win = before * larger
        layer = lay.Layer(track, torch.device("cpu"))
        geometry = layer.geometry(index)
        x0, y0, x1, y1 = box = layer.box(index, geometry, picture.shape[1], picture.shape[0])
        if x1 - x0 >= 16 and y1 - y0 >= 16:
            cut = torch.from_numpy(np.ascontiguousarray(picture[y0:y1, x0:x1])).permute(2, 0, 1)[None]
            picture[y0:y1, x0:x1] = layer.paint(cut, index, geometry, box, mix)[0].permute(1, 2, 0).numpy()
    finally:
        track.win = before


def _faces_in(picture, least=None):
    """The faces of a picture (BGR)."""
    from . import follow

    def pictures(width, height, first, count):
        small = np.ascontiguousarray(media.resize(picture, width, height)[..., ::-1])
        return iter([small] * count)
    return follow.follow(pictures, picture.shape[1], picture.shape[0], 1, least=least or follow.SMALLEST)


def on_picture(picture, skin):
    """-> (the picture with the skin on, BGR, 8 bits, how many faces got it)"""
    from . import lay
    mix, tracks = mix_of(skin), _faces_in(picture)
    if not mix or not tracks:
        return picture, len(tracks)
    painted = picture[..., ::-1].astype(np.float32) / 255
    for track in tracks:
        _one(track, 0, painted, mix)
    lay.forget()
    return (painted[..., ::-1] * 255).round().clip(0, 255).astype(np.uint8), len(tracks)


def spot(track, index):
    """left, top, right, bottom of the face in one of its pictures, in pixels"""
    points = (track.P[index][:468, :2] + .5) * track.win[index, 0] + track.win[index, 1:]
    return np.concatenate([points.min(0), points.max(0)])


_stills = threading.Lock()
_recent = OrderedDict()  # the faces around the last few pictures that were asked for: another slider never follows again


def still(source, clip, key, frame, shot, skin, width, face, folder):
    """One picture close to a face, before and after -> what the protocol calls the answer to `skin`.
    source: the picture (BGR), or None for a video. key: names the file. shot: its first frame and the one after its last.
    width: how wide the finished picture will be. face: [x, y], shares of the picture, picks another face than the biggest."""
    from . import lay
    with _stills:  # one at a time
        if source is not None:
            frame, first, count, larger_than = 0, 0, 1, source.shape[1]
        else:
            start, end = shot
            frame = min(max(frame, start), end - 1)
            first = max(min(frame - AROUND, end - 2 * AROUND - 1), start)
            count, larger_than = min(2 * AROUND + 1, end - first), clip.width
        larger = max(min(width / larger_than, 3840 / larger_than), 1.0)
        name = (key, first, count, round(larger, 3))
        if name not in _recent:
            from . import follow
            least = follow.SMALLEST / larger  # the render makes the face larger before it gets its skin
            _recent[name] = _faces_in(source, least) if source is not None else follow_shot(clip, first, first + count, clip.tags, None, least=least)
        _recent.move_to_end(name)
        while len(_recent) > 6:
            _recent.popitem(last=False)
        here = [(track, frame - first - track.start) for track in _recent[name] if 0 <= frame - first - track.start < track.n]
        if not here:
            raise UserError("No face is big enough in this picture. Move to a moment where a face is closer." if source is None
                            else "No face in this picture is big enough.")
        picture = source if source is not None else next(iter(media.small_frames(clip, clip.width, clip.height, frame, 1)))[..., ::-1]
        wide, high = round(picture.shape[1] * larger), round(picture.shape[0] * larger)
        before = media.resize(np.ascontiguousarray(picture), wide, high)[..., ::-1].astype(np.float32) / 255
        after, mix = before.copy(), mix_of(skin)
        spots = [spot(track, index) / ([picture.shape[1], picture.shape[0]] * 2) for track, index in here]
        if mix:
            for track, index in here:
                _one(track, index, after, mix, wide / picture.shape[1])
            lay.forget_later()
        faces = [{"x": float(l + r) / 2, "y": float(t + b) / 2, "width": float(r - l), "height": float(b - t)} for l, t, r, b in spots]
        pick = min(range(len(faces)), key=lambda i: np.hypot(faces[i]["x"] - face[0], faces[i]["y"] - face[1])) if face else 0
        chosen = faces[pick]
        side = max(chosen["height"] * high * 1.45, chosen["width"] * wide * 1.25)
        w, h = min(int(side * 1.5), wide), min(int(side), high)
        x, y = int(min(max(chosen["x"] * wide - w / 2, 0), wide - w)), int(min(max(chosen["y"] * high - h * .55, 0), high - h))
        from ..work import digest
        files = []
        for kind, image in (("before", before), ("after", after)):
            facts = [key, frame, wide, pick, *([json.dumps(skin, sort_keys=True)] if kind == "after" else [])]
            file = Path(folder) / f"{kind}_{digest(*facts)}.png"
            if not file.is_file():
                media.save_image((image[y:y + h, x:x + w, ::-1] * 255).round().clip(0, 255).astype(np.uint8), file)
            files.append(str(file))
        shown = sorted(Path(folder).glob("*.png"), key=lambda path: path.stat().st_mtime)
        for old in shown[:-24]:
            if str(old) not in files:
                media.remove(old)
        return {"before": files[0], "after": files[1], "faces": faces, "face": pick, "width": w, "height": h, "frame": frame}
