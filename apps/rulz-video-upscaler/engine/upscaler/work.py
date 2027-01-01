"""The work folder: finished parts that a later start uses again, cut shots, small pictures and previews."""
import dataclasses
import hashlib
import json
import os
import re
import shutil
import threading
from pathlib import Path

from . import media, skin
from .errors import UserError
from .refine import shots
from .skin import box

FOLDERS = ("parts", "shots", "thumbs", "previews", "skin", "stills", "wangp")
MEASURED = {"frames": int, "fps": float, "start": float, "steady": bool, "interlaced": bool}  # of a Clip: only a look at all of it tells


def digest(*facts):
    return hashlib.sha1(json.dumps(facts, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


def plain_name(name, fallback="video"):
    """The start of a file name for our own folders: letters and digits only."""
    return re.sub(r"[^A-Za-z0-9]+", "_", os.path.splitext(str(name))[0]).strip("_")[:40] or fallback


class Work:
    def __init__(self, folder):
        self.folder = Path(folder).resolve()
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise UserError(f"Could not make the folder {self.folder}: {error.strerror or error}.") from None
        for part in self.folder.glob("*/*.part.*"):  # half a file of an engine that was ended: nobody uses it again
            try:
                part.unlink()
            except OSError:
                pass
        # What a render needs only while it runs, also the photos it was given. One that was ended hard had no time to clear it
        # (Job._tidy), and nothing goes on from there: finished parts were moved to "parts".
        shutil.rmtree(self.folder / "wangp", ignore_errors=True)
        shutil.rmtree(self.folder / "follow", ignore_errors=True)
        self._cuts_file = self.folder / "cuts.json"
        self._lock = threading.RLock()  # the cuts file
        self._looking = {}  # stamp -> the lock of the one who is reading that video
        self._clips = {}  # stamp -> what a first look told about it
        self._mending = {}  # stamp -> the lock of the one who looks at its clock
        self._leaps = {}  # stamp -> whether its clock leaps

    def path(self, kind, *names):
        assert kind in FOLDERS
        return self.folder.joinpath(kind, *names)

    # ---- finished parts: named after everything that made them, so the file's name is the whole record ----

    def part(self, key, suffix=".mp4"):
        return self.path("parts", key + suffix)

    def keep(self, file, key):
        """Move a finished file to its place."""
        target = self.part(key, Path(file).suffix.lower())
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(file), str(target))
        return target

    # ---- the cuts of a video, found once ----

    def _all_cuts(self):
        try:
            found = json.loads(self._cuts_file.read_text(encoding="utf-8"))
            return found if isinstance(found, dict) else {}
        except (OSError, ValueError):
            return {}

    def _known(self, stamp):
        """What was found in this video before, else None."""
        with self._lock:
            known = self._all_cuts().get(stamp)
        usable = isinstance(known, dict) and isinstance(known.get("cuts"), list) and all(isinstance(known.get(key), kind) for key, kind in MEASURED.items())
        return known if usable and known["frames"] > 0 and known["fps"] > 0 else None

    def readable(self, path):
        """The file to read: this one, or a copy with one clock when it is made of pieces."""
        media.refuse_lists(path)
        if os.path.splitext(path)[1].lower() not in media.PIECES:
            return path
        stamp = media.stamp_of(path)
        copy = self.path("previews", f"{plain_name(os.path.basename(path))}_{digest(stamp)}_whole.mkv")
        with self._lock:
            own = self._mending.setdefault(stamp, threading.Lock())
        with own:
            if copy.is_file():
                return str(copy)
            if stamp not in self._leaps:
                self._leaps[stamp] = media.clock_leaps(path)
            return media.with_one_clock(path, str(copy)) if self._leaps[stamp] else path

    def clip(self, path):
        """-> (the video as well as it is known by now, whether all of it was looked at)"""
        stamp, file = media.stamp_of(path), self.readable(path)
        known = self._known(stamp)
        with self._lock:
            clip = self._clips.get(stamp)
        if clip is None or clip.path != file:
            clip = media.probe(file) if known else media.quick_look(file)
            with self._lock:
                self._clips = dict([*self._clips.items(), (stamp, clip)][-20:])
        return (dataclasses.replace(clip, **{key: known[key] for key in MEASURED}) if known else clip), bool(known)

    def describe(self, path):
        """The `source` of the protocol."""
        path = os.path.abspath(path)
        media.stamp_of(path)
        return media.describe(path, *(() if media.is_image(path) else self.clip(path)))

    def cuts(self, path, check=lambda: None):
        """(cuts, the video as it really is)"""
        stamp = media.stamp_of(path)
        with self._lock:
            own = self._looking.setdefault(stamp, threading.Lock())
        with own:
            known = self._known(stamp)
            if not known:
                cuts, clip = shots.find_cuts(media.probe(self.readable(path)), check)
                known = {"cuts": cuts, **{key: kind(getattr(clip, key)) for key, kind in MEASURED.items()}}
                with self._lock:
                    everything = self._all_cuts()
                    everything.pop(stamp, None)
                    everything[stamp] = known
                    part = self._cuts_file.with_suffix(".part")
                    part.write_text(json.dumps(dict(list(everything.items())[-200:])), encoding="utf-8")
                    os.replace(part, self._cuts_file)
            return [int(cut) for cut in known["cuts"]], self.clip(path)[0]

    # ---- pictures for the window ----

    def thumbs(self, path, frames, width):
        path = os.path.abspath(path)
        clip = None if media.is_image(path) else self.clip(path)[0]
        # The number of a frame says something else once the whole video was looked at.
        clock = [] if clip is None else [clip.fps, clip.start, clip.steady]
        folder = self.path("thumbs", f"{plain_name(os.path.basename(path))}_{digest(media.stamp_of(path), *clock)}")
        return media.thumbs(path, frames, width, str(folder), clip)

    def preview(self, path, check=lambda: None):
        path = os.path.abspath(path)
        suffix = ".jpg" if media.is_image(path) else ".mp4"
        clip = None if media.is_image(path) else self.clip(path)[0]
        return media.preview(path, str(self.path("previews", f"{plain_name(os.path.basename(path))}_{digest(media.stamp_of(path))}{suffix}")), check, clip)

    def skin(self, path, frame, shot, how, width, face):
        """One picture of a video, or the picture, before and after Real skin."""
        path = os.path.abspath(path)
        stamp, picture = media.stamp_of(path), media.is_image(path)
        clip = None if picture else self.clip(path)[0]
        clock = [] if clip is None else [clip.fps, clip.start, clip.steady]
        return skin.still(media.read_image(path) if picture else None, clip, digest(stamp, *clock), frame, shot, how, width, face, self.path("stills"))

    def follow(self, path, shot, frame, centre, size, say, check):
        """Where a box has to be so that it goes with the face in it."""
        path = os.path.abspath(path)
        if media.is_image(path):
            raise UserError("A picture does not move.")
        clip = self.clip(path)[0]  # the file for it has a folder of its own, which `clear` leaves alone
        shot = (shot[0], min(shot[1], clip.frames))
        if frame >= shot[1]:
            raise UserError("This frame is not in the shot.")
        return box.follow_box(clip, shot, frame, centre, size, str(self.folder / "follow" / "shot.part.mp4"), say, check)

    def faces(self, path, frame):
        """Where the faces are in one picture of a video, or in the picture."""
        path = os.path.abspath(path)
        media.stamp_of(path)  # says so when the file is gone
        picture = media.is_image(path)
        clip = None if picture else self.clip(path)[0]
        if not 0 <= frame < (1 if picture else clip.frames):
            raise UserError("A picture has only one frame." if picture else f"This frame is not in the video. It has {clip.frames}.")
        return box.find_faces(media.read_image(path)[..., ::-1] if picture else media.few_frames(clip, frame, 1)[0])

    # ---- size and clearing ----

    def _files(self):
        for kind in FOLDERS:
            for folder, _, names in os.walk(self.folder / kind):
                for name in names:
                    yield os.path.join(folder, name)

    def usage(self):
        total = 0
        for file in self._files():
            try:
                total += os.path.getsize(file)
            except OSError:
                pass
        return total

    def clear(self):
        """-> bytes given back. A file that is being shown may stay until the next time."""
        before = self.usage()
        for kind in FOLDERS:
            shutil.rmtree(self.folder / kind, ignore_errors=True)
        return before - self.usage()
