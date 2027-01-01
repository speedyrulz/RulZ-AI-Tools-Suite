"""One render, start to finish: cut the shots, redraw the whole picture, redraw the boxes, lay them back, join, save.

A job gets everything it needs from its start command. Finished parts are kept in the work folder under a name made from
all that went into them, so a second start only renders what changed, also after a stop or a crash."""
import os
import re
import shutil
import threading
import time
import traceback
import uuid
from pathlib import Path

import numpy as np

from . import media, skin
from .errors import CardFull, Stopped, UserError, sentence
from .refine import areas, faithful, recipes, shots, taomate
from .wangp import card_memory, computer_memory
from .work import digest

MODES = ("upscale", "objects", "hdr", "taomate", "skin")
SPEEDS = ("fast", "full")
HOW = ("one", "apart")
RECIPE = 2  # goes up when the same settings give another picture: parts kept from before are then not used
STILL_FRAMES = 17
LARGEST_STILL = 4096
MEMORY_FOR_THE_REST = 8  # GB for Windows and the model while an HDR video is made
SKIN_WEIGHT = 3.0  # of a frame, in the units of Job._weight
SKIN_AT_ONCE = 200  # frames of one shot that are surely followed in one go, see PIECE in skin/follow.py
HDR_LONGEST = 2993  # WanGP keeps an HDR video in memory until it is complete, and takes 3000 frames at most


# ---- the start command ----

def read_spec(spec):
    """The `job` of a start command, checked. Every sentence here can reach the person."""
    if not isinstance(spec, dict):
        raise UserError("The start command has no job.")
    source = spec.get("source")
    if not isinstance(source, str) or not os.path.isfile(source):
        raise UserError("The video is not there any more. Open it again.")
    for key, allowed in (("mode", MODES), ("speed", SPEEDS), ("size", tuple(recipes.SIZES)), ("how", HOW)):
        if spec.get(key) not in allowed:
            raise UserError(f"Unknown {key}: {spec.get(key)!r}.")
    output = spec.get("output")
    if not isinstance(output, str) or not os.path.isabs(output):
        raise UserError("Pick a folder for the results in Settings first.")
    boxes = []
    for number, box in enumerate(spec.get("boxes") or [], 1):
        try:
            keys = {int(frame): (float(spot[0]), float(spot[1])) for frame, spot in box["keys"].items()}
            boxes.append({"id": str(box["id"]), "name": str(box.get("name") or f"Box {number}")[:60], "text": str(box.get("text") or ""),
                          "photo": box.get("photo") or None, "size": min(max(float(box["size"]), 0.05), 1.0),
                          "trust": min(max(float(box.get("trust", 1.0)), 0.4), 1.0), "moves": bool(box.get("moves")), "keys": keys})
        except (KeyError, TypeError, ValueError, IndexError, AttributeError):
            raise UserError(f"Box {number} is not complete. Remove it and draw it again.") from None
        if not keys:
            raise UserError(f"Box {number} has no place on the picture. Remove it and draw it again.")
    return {"source": os.path.abspath(source), "mode": spec["mode"], "speed": spec["speed"], "size": spec["size"], "how": spec["how"],
            "cuts": [int(cut) for cut in spec.get("cuts") or [0]], "skipped": {int(cut) for cut in spec.get("skipped") or []},
            "output": output, "boxes": [] if spec["mode"] in ("taomate", "skin") else boxes,
            "faithful": bool(spec.get("faithful")) and spec["mode"] not in ("hdr", "taomate", "skin"),
            "taomate": read_taomate(spec.get("taomate")) if spec["mode"] == "taomate" else None, "skin": read_skin(spec)}


def read_skin(spec):
    """How Real skin is laid on the faces, or None. HDR has none."""
    if spec["mode"] == "skin" or spec.get("skin") is not None and spec["mode"] != "hdr":
        found = skin.read(spec.get("skin"))
        if skin.mix_of(found):
            return found
        if spec["mode"] == "skin":
            raise UserError("Every slider of Real skin is at zero, so nothing would change. Turn one up.")
    return None


def read_taomate(given):
    """What the person gave TaoMate: {"photos": [{"photo", "text", "shot"}], "text", "repaint"}"""
    try:
        photos = [{"photo": str(item["photo"]), "text": str(item.get("text") or "")[:300], "shot": None if item.get("shot") is None else int(item["shot"])}
                  for item in given["photos"]]
        repaint = min(max(float(given["repaint"]), taomate.REPAINT[0]), taomate.REPAINT[1])
        text = str(given.get("text") or "")[:2000]
    except (KeyError, TypeError, ValueError, AttributeError):
        raise UserError("The photos for TaoMate are not complete. Remove them and add them again.") from None
    if len(photos) > taomate.MAX_PHOTOS:
        raise UserError(f"TaoMate takes {taomate.MAX_PHOTOS} photos at most. Remove one first.")
    return {"photos": photos, "text": text, "repaint": round(repaint, 2)}


def boxes_of_shots(boxes, all_shots):
    """{shot number: its boxes}. A box belongs to the shot that holds its first key; keys are counted from the shot's start."""
    found = {}
    for box in boxes:
        first = min(box["keys"])
        number = next((index for index, (start, end) in enumerate(all_shots) if start <= first < end), 0)
        start, end = all_shots[number]
        keys = {frame - start: spot for frame, spot in box["keys"].items() if start <= frame < end} or {0: box["keys"][first]}
        found.setdefault(number, []).append({**box, "keys": keys})
    return found


def can_write(folder):
    """Before hours of rendering, not after them."""
    trial = Path(folder) / f".rulz-{uuid.uuid4().hex[:8]}"
    try:
        trial.parent.mkdir(parents=True, exist_ok=True)
        trial.write_bytes(b"")
        media.remove(trial)
    except OSError as error:
        raise UserError(f"Could not write to the folder {folder}: {error.strerror or error}. Pick another folder in Settings.") from None


# ---- telling the app how far it is ----

PAUSE = 0.2  # seconds between two messages about the progress, unless the state changes


class Progress:
    """The `job` of the job events. The bar covers the whole job and only moves forward."""

    def __init__(self, job_id, emit):
        self.emit, self.lock = emit, threading.RLock()
        self.started = time.monotonic()
        self.total = self.done = self.weight = 0.0
        self.moving = None  # (time, progress) when the first picture was being made: what the time left is counted from
        self.sent = 0.0
        self.pending = False
        self.view = {"id": job_id, "state": "starting", "stage": "Starting", "detail": "", "progress": 0.0, "elapsed": 0.0, "left": None,
                     "part": None, "shot": None, "download": None, "kept": 0, "result": None, "error": None}

    def change(self, now=False, **facts):
        with self.lock:
            if self.view["state"] == "stopping" and facts.get("state") == "running":
                return
            now = now or facts.get("state", self.view["state"]) != self.view["state"]
            self.view.update(facts)
            self.pending = True
            self.send(now)

    def send(self, now=False):
        with self.lock:
            moment = time.monotonic()
            if not self.pending or not now and moment - self.sent < PAUSE:
                return
            self.sent, self.pending = moment, False
            self.view["elapsed"] = round(moment - self.started, 1)
            self.view["left"] = self._left(moment)
            self.emit(dict(self.view))

    def beat(self):
        """Once a second: the clock goes on while nothing else changes."""
        with self.lock:
            self.pending = True
            self.send()

    def _left(self, moment):
        if self.moving is None or self.view["state"] != "running":
            return None
        since, at = moment - self.moving[0], self.view["progress"] - self.moving[1]
        return round(since * (1 - self.view["progress"]) / at) if since > 15 and at > 0.02 else None

    def step(self, weight, **facts):
        """The step before is done, the next one starts."""
        with self.lock:
            self.done += self.weight
            self.weight = weight
            self.at(0.0, **facts)

    def at(self, share, making=False, **facts):
        with self.lock:
            now = min((self.done + self.weight * min(max(share, 0.0), 1.0)) / self.total, 0.999) if self.total else 0.0
            facts["progress"] = round(max(self.view["progress"], now), 4)
            if making and self.moving is None:
                self.moving = (time.monotonic(), facts["progress"])
            self.change(**facts)


def share_of_render(percent, windows=None, second=False):
    """WanGP's 0 to 98 by phase -> how much of the time has passed. Loading and reading the words take little of it.
    windows: of the second pass, when there are two. WanGP lets both passes run from 20 to 85, with a 95 at the end of each, so
    only its words tell which one it is (`second`). The first is 8 steps over one window, the second 3 steps over this many."""
    points = ((0, 0.0), (20, 0.08), (85, 0.86), (98, 1.0))
    if windows:
        total = 14 + 3 * windows  # as in Job._weight: 2 to read, 8 for the first pass, 4 to make the pictures
        read, first, both = 2 / total, 10 / total, 1 - 4 / total
        points = ((0, first), (20, first), (85, both), (95, both), (98, 1.0)) if second else ((0, 0.0), (20, read), (85, first), (98, first))
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if percent <= x1:
            return y0 + (y1 - y0) * (max(percent, x0) - x0) / (x1 - x0)
    return 1.0


WORDS = (("saving", ""), ("loading", "Loading the model"), ("model loaded", "The model is loaded"), ("pinning", "Loading the model"),
         ("extracting", "Reading the clip"), ("encoding control", "Reading the clip"), ("encoding prompt", "Reading the words"),
         ("denoising", "Refining"), ("converting sdr", "Changing to HDR"), ("upscaling phase", "Enlarging the draft"),
         ("vae decoding", "Turning it into pictures"))
PASSES = ((("first p", "phase 1"), ", first pass"), (("second p", "phase 2"), ", second pass"))  # not "Denoising First Step"


def plain_status(text, update=None):
    """WanGP's status line in plain words: "Denoising Second Pass | 12.1s / 30s" -> "Refining, second pass 2/3"."""
    text = re.sub(r"\s+", " ", re.sub(r"<[^>]*>", " ", str(text or "")))
    text = re.sub(r"Sliding Window \d+/\d+[\s,|-]*", "", text).split("|")[0].strip()[:100]  # the bar counts the windows
    low = text.lower()
    for start, words in WORDS:
        if low.startswith(start):
            text = words
            if words in ("Refining", "Changing to HDR"):
                text += next((said for marks, said in PASSES if any(mark in low for mark in marks)), "")
                step, steps = getattr(update, "current_step", None), getattr(update, "total_steps", None)
                text += f" {step}/{steps}" if step and steps else ""
            break
    return text


# TaoMate's own steps, how far each one is, from where to where, and what the person reads.
TAOMATE_STEPS = (("preparing source", 0.0, 0.0, "Reading the clip"), ("vae encoding", 0.0, 0.1, "Reading the clip"),
                 ("encoding source audio", 0.1, 0.12, "Reading the clip"),
                 ("encoding reference", 0.12, 0.14, "Looking at the photos"), ("encoding text", 0.14, 0.18, "Reading the words"),
                 ("upscaling video latents", 0.18, 0.22, "Enlarging the draft"), ("taomate-refvsr", 0.22, 0.8, "Redrawing"),
                 ("decoding", 0.8, 0.8, "Turning it into pictures"), ("vae decoding", 0.8, 1.0, "Turning it into pictures"))


def taomate_step(phase, done, total):
    """-> (how much of a piece is done, words), or None for a step that is not known."""
    low = str(phase or "").lower()
    for name, start, end, said in TAOMATE_STEPS:
        if low.startswith(name):
            share = min(max(done or 0, 0) / total, 1) if total else 0
            return start + (end - start) * share, f"{said} {done}/{total}" if said == "Redrawing" and done and total else said
    return None


# ---- the render ----

class Job:
    def __init__(self, spec, work, wangp, emit):
        self.id = uuid.uuid4().hex[:8]
        self.spec, self.work, self.wangp = read_spec(spec), work, wangp
        self.stop_asked = threading.Event()
        self.over = threading.Event()
        self.progress = Progress(self.id, emit)
        self.picture = None  # the source, when it is a picture
        self.notes = []  # sentences for the person, shown with the result
        self.kept = []  # how much of every finished picture is the clip's own
        self.kept_in = {}  # the same inside each box, by its id: (its name, shares)
        self.skinned = 0  # faces that got Real skin
        self.followed = []  # the shots they were looked for in
        self.all_there = False  # nothing has to be rendered, only put together
        if self.spec["mode"] == "objects" and not self.spec["boxes"]:
            raise UserError("Nothing to refine yet: draw a box around a face or an object first.")
        can_write(self.spec["output"])

    # ---- stopping ----

    def stop(self):
        if self.over.is_set() or self.stop_asked.is_set():
            return False
        self.stop_asked.set()
        self.progress.change(state="stopping", stage="Stopping", detail="")
        return True

    def check(self):
        if self.stop_asked.is_set():
            raise Stopped()

    # ---- the whole thing ----

    def run(self):
        """Runs on the engine's main thread. Never raises: the last event says how it ended."""
        threading.Thread(target=self._beat, daemon=True).start()
        end = {"state": "stopped", "stage": "Stopped", "detail": ""}
        try:
            self.check()
            result = self._image() if media.is_image(self.spec["source"]) else self._video()
            end = {"state": "done", "stage": "Done", "detail": "", "progress": 1.0, "result": result}
        except Stopped:
            pass
        except UserError as error:
            end = {"state": "error", "stage": "Stopped by a problem", "detail": "", "error": str(error)}
        except Exception as error:
            traceback.print_exc()
            end = {"state": "error", "stage": "Stopped by a problem", "detail": "",
                   "error": sentence(error) or "Something went wrong in the engine. The log on the Engine page has the details."}
        finally:
            self.over.set()
            self._tidy()
            if self.stop_asked.is_set() and end["state"] == "error":
                end = {"state": "stopped", "stage": "Stopped", "detail": ""}
            self.progress.change(now=True, download=None, part=None, shot=None, **end)

    def _beat(self):
        while not self.over.wait(1.0):
            self.progress.beat()

    def _temp(self, name):
        """A file for this job only, in the folder WanGP writes to as well."""
        file = self.work.path("wangp", f"{self.id}_{name}")
        file.parent.mkdir(parents=True, exist_ok=True)
        return file

    def _tidy(self):
        """What is worth keeping was moved out of there."""
        folder = self.work.path("wangp")
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True, exist_ok=True)

    # ---- the parts that need the model ----

    def _render(self, settings, how, frames, second_pass=None):
        """One job of LTX in WanGP with its progress shown. -> the file it made. second_pass: its windows, when there is one."""
        windows = recipes.passes(frames)
        best, window, second = 0.0, 0, False

        def on_status(text, update):
            nonlocal best, window, second
            said = plain_status(text, update)
            if update is None:
                self.progress.change(detail=said or self.progress.view["detail"])
                return
            percent = float(getattr(update, "progress", 0) or 0)
            count = max(int(getattr(update, "window_count", 0) or 0) or windows, 1) if percent > 22 else windows
            number = min(max(int(getattr(update, "window_index", 1) or 1), 1), count)
            low = str(text or "").lower()
            window, second = number, second and window == number or "second p" in low or "phase 2" in low
            if second_pass and not second and low.startswith("vae decoding"):  # the last step of the first pass says so too
                said = "Enlarging the draft"
            self.progress.change(detail=said or self.progress.view["detail"])
            best = max(best, (number - 1 + share_of_render(percent, second_pass, second)) / count)
            self.progress.at(best, making=percent >= 20, **({"download": None} if percent > 22 else {}))

        self.check()
        return self.wangp.render(settings, how, on_status, self._on_download, self.stop_asked.is_set)

    def _on_download(self, report):
        if not report or not report.get("filename"):
            self.progress.change(now=True, download=None)
            return
        total = report.get("total")
        self.progress.change(detail="Downloading a model", download={
            "name": report["filename"], "done": int(report.get("completed") or 0), "total": int(total) if total else None,
            "speed": int(report.get("speed") or 0)})

    def _room_key(self, identity):
        facts = [RECIPE, "hdr" if self.spec["mode"] == "hdr" else "room", identity, self.spec["size"]]
        return "whole_" + digest(*facts, "full" if self.spec["mode"] == "hdr" else self.spec["speed"])

    def _box_key(self, identity, box):
        photo = None
        if box["photo"]:
            try:
                photo = digest(Path(box["photo"]).read_bytes().hex())
            except OSError:
                raise UserError(f"The photo of {box['name']} is not there any more. Add it again, or remove it.") from None
        return "box_" + digest(RECIPE, identity, box["size"], box["moves"], sorted(box["keys"].items()), box["text"].strip(), photo, box["trust"])

    def _weight(self, kind, clip):
        """How long a part takes, in rough units: windows x steps, plus reading and writing."""
        if kind == "box":
            return clip.frames * 9.0
        if kind == "taomate":
            return clip.frames * 20.0
        width, height = recipes.render_size(clip.width, clip.height, self.spec["size"])
        rest = 14.0 if self.spec["mode"] == "hdr" else 6.0  # HDR makes a draft first
        steps = 8 if self.spec["mode"] != "hdr" and self.spec["speed"] == "full" else 3
        return clip.frames * (rest + steps * recipes.windows_of(width, height))

    def _plan(self, clip, identity, boxes):
        """What a shot needs: [(kind, key, what it is about)]. That is the box of a box, and photos and words for TaoMate."""
        steps = [] if self.spec["mode"] in ("objects", "skin") else [("whole", self._room_key(identity), None)]
        return steps + [("box", self._box_key(identity, box), box) for box in boxes]

    def _refine(self, clip, plan, still=False):
        """The parts of one shot -> (the whole picture or None, [(box, its finished part)]). still: parts are PNGs."""
        suffix = ".png" if still else ".mp4"
        room, refined = None, []
        for kind, key, box in plan:
            self.check()
            name = (box["name"] if kind == "box" else "The whole picture with TaoMate" if kind == "taomate"
                    else "The whole picture in HDR" if self.spec["mode"] == "hdr" else "The whole picture")
            self.number += 1
            kept = self.work.part(key, suffix)
            if kept.is_file():
                self.progress.change(kept=self.progress.view["kept"] + 1)
            else:
                self.progress.step(self._weight(kind, clip), stage=name, detail="Getting ready", part={"n": self.number, "of": self.parts})
                made = (self._box(clip, key, box, still) if kind == "box" else self._taomate(clip, key, box) if kind == "taomate"
                        else self._room(clip, key, still))
                self.work.keep(made, key)
            if kind == "box":
                refined.append((box, kept))
            else:
                room = kept
        return room, refined

    def _picture_of(self, made, still):
        """A still: the PNG saved from the model's own pixels, or the middle of the clip when that did not work."""
        if os.path.isfile(still):
            return still
        clip = media.probe(made)
        frames = list(media.frames_of(clip))
        return media.save_image(frames[len(frames) // 2], still)

    def _room(self, clip, key, still):
        width, height = recipes.render_size(clip.width, clip.height, self.spec["size"])
        hdr = self.spec["mode"] == "hdr"
        settings, how = recipes.room_settings(clip.path, clip.frames, width, height, self.spec["speed"], hdr, 0 if still else recipes.SPARE)
        picture = str(self._temp(f"{key}.png")) if still else None
        made = self._render(settings, {**how, "still": picture}, clip.frames, recipes.windows_of(width, height) if hdr else None)
        return self._picture_of(made, picture) if still else made

    # ---- TaoMate ----

    @property
    def _drawn_by(self):
        return "MiniMax H3 with TaoMate-RefVSR" if self.spec["mode"] == "taomate" else "LTX-2.5"

    def _taomate_plan(self, clip, identity, source, start, end, starts):
        """What a shot needs: its photos and words are those of this shot."""
        given = self.spec["taomate"]
        photos, prints = taomate.photos_for(given["photos"], start, starts), []
        for photo in photos:
            try:
                prints.append(digest(Path(photo["photo"]).read_bytes().hex()))
            except OSError:
                raise UserError(f"A photo for TaoMate is not there any more{' (' + photo['text'] + ')' if photo['text'] else ''}. Remove it and add it again.") from None
        words = taomate.words([photo["text"] for photo in photos], given["text"])
        key = "taomate_" + digest(taomate.RECIPE, identity, self.spec["size"], given["repaint"], words, prints)
        return [("taomate", key, {"photos": photos, "words": words, "repaint": given["repaint"], "from": (source, start, end)})]

    def _taomate(self, clip, key, asked):
        """One shot, drawn as a whole. When it does not fit on the card it is drawn once more in four parts of the picture."""
        scale, inside, size = taomate.sizes(clip.width, clip.height, self.spec["size"])
        self.progress.change(detail="Reading the clip")
        file = self._with_sound(clip, key, *asked["from"])
        lift = self._light_of(clip)
        pictures = [media.save_image(media.read_image(photo["photo"]), str(self._temp(f"{key}_{number}.png"))) for number, photo in enumerate(asked["photos"], 1)]
        pieces, drawing = taomate.pieces(clip.frames), False
        memory = card_memory()
        ways = ("2x2",) if memory and memory < taomate.SMALL_CARD else ("Off", "2x2")

        def tell(phase, done, total, piece):
            nonlocal drawing
            drawing = True
            step = taomate_step(phase, done, total)
            if step:
                self.progress.at((piece - 1 + step[0]) / pieces, making=True, detail=step[1], download=None)

        def on_status(text, update):
            """Loading and saving. While it draws, `tell` knows more."""
            said = plain_status(text, update)
            if said and not drawing:
                self.progress.change(detail=said)

        for way in ways:
            self.check()
            how = {"kind": "taomate", "part": taomate.part_for(clip.frames), "inside": inside, "size": size, "scale": scale, "lift": lift, "tiling": way,
                   "words": asked["words"], "repaint": asked["repaint"], "tell": tell, "frames": lambda start, count: self._frames(clip, start, count)}
            try:
                return self.wangp.render(taomate.settings(file, scale, asked["words"], asked["repaint"], pictures, way), how, on_status,
                                         self._on_download, self.stop_asked.is_set)
            except CardFull:
                if way == ways[-1]:
                    raise
                print("[engine] TaoMate: not enough graphics memory, once more in four parts of the picture")
                drawing = False
                self.progress.change(detail="Not enough graphics memory: once more in smaller parts")
                self.wangp.release()

    def _with_sound(self, clip, key, source, start, end):
        """The shot with its own sound: TaoMate listens to it. Its colour note stays, or WanGP would read other
        colours. Not when it is handed over at another speed (see shots.model_fps)."""
        if not source.audio or media.rate(clip.fps) != media.rate(source.fps):
            return clip.path
        return media.seal(clip.path, self._temp(f"{key}_sound.mp4"), source.path, clip.fps, media.WRITTEN, sound_from=source.start + start / source.fps,
                          seconds=(end - start) / source.fps, drawn_by=self._drawn_by)

    def _frames(self, clip, start, count):
        """Some frames in a row, RGB."""
        out = []
        for index, frame in enumerate(media.frames_of(clip, start + count)):
            self.check()
            if index >= start:
                out.append(np.ascontiguousarray(frame[..., ::-1]))
        return out

    def _light_of(self, clip):
        """How dark the clip is, from some of its frames."""
        step, seen = max(clip.frames // 24, 1), []
        for index, frame in enumerate(media.frames_of(clip)):
            self.check()
            if index % step == 0:
                seen.append(frame[::4, ::4].copy())
        return taomate.lift_for(np.stack(seen)) if seen else 1.0

    def _box(self, clip, key, box, still):
        cut = str(self._temp(f"{key}_cut.mp4"))
        self.progress.change(detail="Cutting it out")
        if still:  # out of the picture itself, not the smaller clip of it
            x, y, w, h = recipes.thing_boxes(self.picture.shape[1], self.picture.shape[0], 1, box)
            self._stand_still(areas.enlarge(self.picture[y:y + h, x:x + w]), cut)
            frames = STILL_FRAMES
        else:
            frames = areas.cut_area(clip, recipes.thing_boxes(clip.width, clip.height, clip.frames, box), cut, lambda index: self.check())
        photo = None
        if box["photo"]:
            photo = media.save_image(areas.place_reference(box["photo"]), str(self._temp(f"{key}_photo.png")))
        picture = str(self._temp(f"{key}.png")) if still else None
        settings, how = recipes.area_settings(cut, recipes.words(box["text"]), frames, box["trust"], 0 if still else recipes.SPARE)
        made = self._render(settings, {**how, "reference": photo, "still": picture}, frames)
        return self._picture_of(made, picture) if still else made

    # ---- Real skin ----

    @property
    def _comment(self):
        """The note in the finished file when there is skin on it, else None: the usual one."""
        if not self.skinned:
            return None
        return skin.COMMENT if self.spec["mode"] == "skin" else f"Upscaled with AI (RulZ Video Upscaler, WanGP, {self._drawn_by}). {skin.CREDIT}"

    def _skin_key(self, *facts):
        return digest(skin.version(), RECIPE, *facts)

    def _faces(self, clip, tags, shots):
        """Follow the faces in these shots: [(first frame, frame after the last, key)] -> what `skin.lay_on` takes.
        tags: what the colours of the clip mean."""
        frames, before, found = sum(end - start for start, end, _ in shots), 0, []
        self.progress.step(frames * SKIN_WEIGHT * 0.4, stage="Real skin", detail="Looking for faces", part=None)
        for start, end, key in shots:
            def say(share):
                self.progress.at((before + share * (end - start)) / frames, making=self.all_there)
            self.followed.append(key)
            tracks = skin.follow_shot(clip, start, end, tags, self.work.path("skin", key), say, self.stop_asked.is_set)
            self.check()
            found += [(start, end, track) for track in tracks]
            before += end - start
        self.skinned += len(found)
        return found

    def _lay_skin(self, clip, tags, found, target, start, count):
        """-> a file without sound: these frames of the clip with the skin on"""
        self.progress.step(count * SKIN_WEIGHT * 0.6, stage="Real skin", detail="Laying it on the faces", part=None)
        return skin.lay_on(clip, str(target), tags, skin.mix_of(self.spec["skin"]), found, start, count,
                           lambda done: self.progress.at(done / count, making=self.all_there), self.check)

    def _with_skin(self, file, tags, shots, count, name):
        """A finished video of `count` frames with the skin on its faces, or the video itself when nobody is in it."""
        clip = media.probe(file)
        found = self._faces(clip, tags, shots)
        return self._lay_skin(clip, tags, found, self._temp(name), 0, count) if found else file

    def _quick_copy(self, source):
        """Following starts at many places in the video. Where each start has to count all frames before it, that would take hours."""
        self.progress.step(source.frames * 0.3, stage="Preparing the video", detail="", part=None)
        target = str(self._temp("quick.mp4"))
        with media.Writer(target, source.width, source.height, source.fps, crf=4, preset="veryfast", yuv=True) as writer:
            for index, picture in enumerate(media.yuv_frames(source, 0, source.frames)):
                self.check()
                writer.write(picture)
                self.progress.at(index / source.frames, making=self.all_there)
        return media.probe(target)

    def _only_skin(self, source, all_shots, chosen, stamp):
        """Real skin by itself: the video stays as it is, except for the faces."""
        name, folder, whole = self._name(), Path(self.spec["output"]), len(all_shots) == 1
        apart = self.spec["how"] == "apart" and not whole
        frames = sum(end - start for start, end in (all_shots[index] for index in chosen)) if apart else source.frames
        self.progress.total = sum(all_shots[index][1] - all_shots[index][0] for index in chosen) * SKIN_WEIGHT * 0.4 + frames * (SKIN_WEIGHT * 0.6 + 0.3)
        again = not media.finds_frames(source) and (apart or not whole or source.frames > SKIN_AT_ONCE)
        self.progress.total += source.frames * 0.3 if again else 0
        self.all_there = True  # no model has to be loaded, so the time left can be told from the start
        quick = self._quick_copy(source) if again else source
        found = self._faces(quick, source.tags, [(*all_shots[index], self._skin_key(stamp, *all_shots[index])) for index in chosen])
        if not found:
            raise UserError(skin.NO_FACE)
        self._tell_source(source)
        if not apart:
            made = self._lay_skin(source, source.tags, found, self._temp("skin.mp4"), 0, source.frames)
            self.progress.step(source.frames * 0.3, stage="Saving", detail="")
            saved = media.seal(made, self._free(folder, name), source.path, source.fps, source.tags, source.audio, source.start, tell=self._tell,
                               comment=self._comment)
            return self._result([saved], self.spec["source"], [])
        files, before = [], None
        for turn, index in enumerate(chosen, 1):
            start, end = all_shots[index]
            self.progress.change(shot={"n": turn, "of": len(chosen)})
            made = self._lay_skin(quick, source.tags, [one for one in found if one[0] == start], self._temp(f"skin{index}.mp4"), start, end - start)
            self.progress.step((end - start) * 0.3, stage="Saving the shots", detail="")
            files.append(media.seal(made, self._free(folder, f"{name}_shot{index + 1:02d}"), source.path, source.fps, source.tags, source.audio,
                                    sound_from=source.start + start / source.fps, seconds=(end - start) / source.fps, tell=self._tell, comment=self._comment))
            if before is None:
                cut = str(self._temp("cut.mp4"))
                with media.Writer(cut, source.width, source.height, source.fps, crf=4, yuv=True) as writer:
                    for picture in media.yuv_frames(quick, start, end - start):
                        self.check()
                        writer.write(picture)
                before = self._before(source, start, end, cut)
        self.progress.change(shot=None)
        return self._result(files, before, [])

    def _together(self, clip, room, refined, target):
        """Lay the boxes over the picture, and keep the clip where the model lost it. -> a file without sound"""
        base = media.probe(room) if room else clip
        self.progress.step(self._last_step(clip), stage="Putting it together", detail="", part=None)
        places = [(recipes.thing_boxes(clip.width, clip.height, clip.frames, box), media.probe(part)) for box, part in refined]

        def on_frame(index):
            self.check()
            self.progress.at(index / clip.frames, making=self.all_there)

        def on_kept(index, kept):
            self._count_kept(kept, clip.width, clip.height, [(box, areas.box_at(place, index)) for (box, _), (place, _) in zip(refined, places)])
        return areas.paste_back(clip, base, places, target, on_frame, on_kept if self.spec["faithful"] else None)

    def _last_step(self, clip):
        """Its weight: it goes by the size of the result, and comparing with the clip takes longer than laying boxes."""
        width, height = (clip.width, clip.height) if self.spec["mode"] == "objects" else recipes.made_size(clip.width, clip.height, self.spec["size"])
        return clip.frames * (0.75 if self.spec["faithful"] else 0.5) * max(width * height / (1920 * 1088), 1)

    def _count_kept(self, kept, width, height, places):
        """kept: where one finished picture is the clip's, 0 to 1 on a small grid. width, height: of the clip. places: (box, its
        rectangle in the clip's pixels)."""
        self.kept.append(float(kept.mean()))
        rows, columns = kept.shape
        for box, (x, y, w, h) in places:
            top, left = int(y * rows / height), int(x * columns / width)
            inside = kept[top:max(round((y + h) * rows / height), top + 1), left:max(round((x + w) * columns / width), left + 1)]
            self.kept_in.setdefault(box["id"], (box["name"], []))[1].append(float(inside.mean()))

    def _tell_kept(self):
        """Where the model lost the clip, and the clip was kept."""
        share = sum(self.kept) / len(self.kept) if self.kept else 0
        if share < 0.0005:
            return
        yours, switch = ("your video", "Stay true to the clip") if self.picture is None else ("your picture", "Stay true to the picture")
        self._tell(f"In {'about ' + format(share, '.0%') if share >= 0.01 else 'less than 1%'} of the image the model did not match {yours}, so {yours} was kept there.")
        inside = [(name, sum(shares) / len(shares)) for name, shares in self.kept_in.values()]
        lost = [f"{name} about {part:.0%}" for name, part in inside if part >= 0.3]
        if lost:  # the only note with names in it: the app finds it by its first words to take them out (results.ts)
            self._tell(f"Inside your boxes: {', '.join(lost)}.")
        if lost or share >= 0.1:
            self._tell(f"To see all that the model made, switch {switch} off and press Start again: that needs no new render.")

    # ---- a video ----

    def _room_for_hdr(self, source, frames):
        """WanGP keeps every finished HDR picture in the PC's memory until the last one is made, 6 bytes for a pixel."""
        width, height = recipes.made_size(source.width, source.height, self.spec["size"])
        need, there = frames * width * height * 6 / 1024 ** 3, computer_memory()
        if there and need > there - MEMORY_FOR_THE_REST:
            fits = max(int((there - MEMORY_FOR_THE_REST) / need * frames / source.fps), 0)
            raise UserError(f"HDR keeps the whole video in the PC's memory: this one needs about {need:.0f} GB, and the PC has {there:.0f} GB. "
                            + (f"About {fits} seconds of it fit. Shorten it in another program first" if fits else "Use a PC with more memory")
                            + (", or pick Full HD." if self.spec["size"] == "2k" else "."))

    def _video(self):
        spec, work = self.spec, self.work
        self.progress.change(state="running", stage="Looking at the video")
        hdr = spec["mode"] == "hdr"
        if hdr and media.probe(spec["source"]).hdr:
            raise UserError("This video is already HDR.")
        if spec["mode"] == "taomate" and media.probe(spec["source"]).hdr:
            raise UserError("TaoMate works on normal videos, and this one is HDR. Choose Upscale.")
        if spec["mode"] == "skin" and media.probe(spec["source"]).hdr:
            raise UserError(f"{skin.HDR_WORDS} Choose Upscale: that makes a normal video of it, and Real skin can be switched on there.")
        _, source = work.cuts(spec["source"], self.check)
        total = source.frames
        if hdr and total < shots.MIN_SHOT:
            raise UserError(f"HDR needs a video of at least {shots.MIN_SHOT} frames.")
        if hdr and total > HDR_LONGEST:
            raise UserError(f"HDR takes videos of up to {HDR_LONGEST} frames, {int(HDR_LONGEST / source.fps)} seconds for this one. Shorten it in another program first.")
        if hdr:
            self._room_for_hdr(source, total)
        all_shots = [(0, total)] if hdr else shots.shots_of(shots.clean_cuts(spec["cuts"], total), total)
        chosen = [index for index, (start, _) in enumerate(all_shots) if hdr or len(all_shots) == 1 or start not in spec["skipped"]]
        if not chosen:
            raise UserError("Every shot is left out. Turn on at least one shot.")
        if spec["mode"] == "skin":
            return self._only_skin(source, all_shots, chosen, media.stamp_of(spec["source"]))
        boxes = {} if hdr else boxes_of_shots(spec["boxes"], all_shots)
        if spec["mode"] == "objects":
            chosen = [index for index in chosen if boxes.get(index)]
            if not chosen:
                raise UserError("Nothing to refine yet: draw a box around a face or an object in a shot that is turned on.")
        stamp = media.stamp_of(spec["source"])  # not that of `source`: it can be a copy with one clock
        whole = len(all_shots) == 1
        files, clips, plans = {}, {}, {}
        for index in chosen:
            start, end = all_shots[index]
            identity = [stamp, start, end]
            files[index] = work.path("shots", f"{digest(RECIPE, *identity, whole)}.mp4")
            frames = max(end - start, shots.MIN_SHOT) if whole else shots.padded(end - start)
            clips[index] = media.Clip(str(files[index]), source.width, source.height, frames, shots.model_fps(source.fps), tags=source.tags)
            plans[index] = (self._taomate_plan(clips[index], identity, source, start, end, {first for first, _ in all_shots}) if spec["mode"] == "taomate"
                            else self._plan(clips[index], identity, boxes.get(index, [])))
        self._budget(plans, clips, source, 0 if whole and spec["mode"] != "objects" and not boxes else total)
        needed = [index for index in chosen if any(not work.part(key).is_file() for _, key, _ in plans[index]) or spec["mode"] == "objects" or spec["faithful"]
                  or spec["how"] == "apart" and index == chosen[0]]
        self._cut(source, [all_shots[index] for index in needed], [files[index] for index in needed], pad=not whole)

        finished, spots = {}, []
        for turn, index in enumerate(chosen, 1):
            start, end = all_shots[index]
            if not whole:
                self.progress.change(shot={"n": turn, "of": len(chosen)})
            room, refined = self._refine(clips[index], plans[index])
            finished[index] = str(room) if not refined and not spec["faithful"] else self._together(clips[index], room, refined, str(self._temp(f"shot{index}.mp4")))
        self.progress.change(shot=None, part=None)
        self._tell_kept()
        name, folder = self._name(), Path(spec["output"])
        if source.hdr and not hdr:
            self.notes.append("The video was HDR. The result has normal colors.")
        self._tell_source(source)

        def skin_shot(index, start, end):
            """Its frames in the finished file, and a name made from all that went into its pictures."""
            return start, end, self._skin_key(stamp, all_shots[index], whole, spec["mode"], spec["size"], spec["faithful"], [key for _, key, _ in plans[index]])

        if spec["how"] == "apart" and not whole:
            made, before = [], None
            for index in chosen:
                start, end = all_shots[index]
                self.progress.step((end - start) * 0.3, stage="Saving the shots", detail="")
                single = self._joined(source, [(start, end, finished[index])], self._temp(f"apart{index}.mp4"))
                if spec["skin"]:
                    single = self._with_skin(single, source.tags, [skin_shot(index, 0, end - start)], end - start, f"apart{index}_skin.mp4")
                    self.progress.change(stage="Saving the shots", detail="")
                made.append(media.seal(single, self._free(folder, f"{name}_shot{index + 1:02d}"), source.path, source.fps, source.tags,
                                       source.audio, sound_from=source.start + start / source.fps, seconds=(end - start) / source.fps, tell=self._tell,
                                       drawn_by=self._drawn_by, comment=self._comment))
                if before is None:
                    before = self._before(source, start, end, files[index])
                    spots = [recipes.spots(source.width, source.height, end - start, box) for box in boxes.get(index, [])]
            self._tell_no_face()
            return self._result(made, before, spots)

        # A picture that starts after the sound does so in the result too, and the boxes are found by the share of the time.
        late = source.start * source.fps
        for index in chosen:
            start, end = all_shots[index]
            for box in boxes.get(index, []):
                shown = dict(box, name=f"Shot {index + 1}: {box['name']}") if not whole else box
                spots.append(recipes.spots(source.width, source.height, end - start, shown, late + start, late + total))
        final = finished[chosen[0]]
        self.progress.step(total * 0.3, stage="Saving", detail="")
        made_at = None
        made = media.probe(final)
        if whole and (hdr or made.frames == total):
            made_at = made.fps  # not encoded again: the pictures stay as the model made them
        else:
            parts = [(start, end, finished.get(index)) for index, (start, end) in enumerate(all_shots)]
            final = self._joined(source, parts, self._temp("joined.mp4"))
        if spec["skin"]:
            final = self._with_skin(final, source.tags, [skin_shot(index, *all_shots[index]) for index in chosen], source.frames, "skin.mp4")
            self._tell_no_face()
            self.progress.change(stage="Saving", detail="")
        saved = media.seal(final, self._free(folder, name), source.path, source.fps, None if hdr else source.tags, source.audio,
                           source.start, made_at=made_at, tell=self._tell, drawn_by=self._drawn_by, comment=self._comment)
        return self._result([saved], spec["source"], spots)

    def _tell_source(self, source):
        if source.interlaced:
            self.notes.append("The video was interlaced. The result has whole pictures.")
        if not source.steady:
            self.notes.append(f"The video does not run evenly. The result has a steady {source.fps:.4g} frames per second.")

    def _tell_no_face(self):
        if self.spec["skin"] and not self.skinned:
            self._tell(skin.NO_FACE)

    def _tell(self, text):
        if text not in self.notes:
            self.notes.append(text)

    def _budget(self, plans, clips, source, joined):
        """Weigh all steps, so the bar knows how much there is."""
        self.parts, self.number = sum(len(plan) for plan in plans.values()), 0
        weight = source.frames * 0.3 + joined * 0.3
        for index, plan in plans.items():
            weight += sum(self._weight(kind, clips[index]) for kind, key, _ in plan if not self.work.part(key).is_file())
            weight += self._last_step(clips[index]) if self.spec["faithful"] or any(kind == "box" for kind, _, _ in plan) else 0
            weight += clips[index].frames * SKIN_WEIGHT * 0.4 if self.spec["skin"] else 0
        self.progress.total = weight + (source.frames * SKIN_WEIGHT * 0.6 if self.spec["skin"] else 0)
        self.all_there = all(self.work.part(key).is_file() for plan in plans.values() for _, key, _ in plan)

    def _cut(self, source, wanted, files, pad):
        self.progress.step(source.frames * 0.3, stage="Preparing the video", detail="", part=None)

        def on_frame(index):
            self.check()
            self.progress.at((index + 1) / source.frames)
        shots.cut_shots(source, wanted, files, pad, on_frame)

    def _joined(self, source, parts, target):
        count = sum(end - start for start, end, _ in parts)

        def on_frame(index):
            self.check()
            self.progress.at(index / count)
        return shots.join(source, parts, str(target), on_frame)

    def _before(self, source, start, end, cut):
        """The first shot as it was, as a file of its own to compare with."""
        clip = media.probe(cut)
        stamp = media.stamp_of(self.spec["source"])
        target = self.work.path("previews", f"before_{digest(stamp, start, end)}.mp4")
        if not target.is_file():
            plain = shots.join(source, [(start, end, clip.path)], str(self._temp("before.mp4")))
            media.seal(plain, target, source.path, source.fps, source.tags, source.audio, sound_from=source.start + start / source.fps,
                       seconds=(end - start) / source.fps)
        return str(target)

    # ---- a picture ----

    def _image(self):
        spec = self.spec
        if spec["mode"] == "hdr":
            raise UserError("HDR works on videos only.")
        if spec["mode"] == "taomate":
            raise UserError("TaoMate works on videos only.")
        self.progress.change(state="running", stage="Looking at the picture")
        picture = self.picture = media.read_image(spec["source"])
        height, width = picture.shape[:2]
        stamp = media.stamp_of(spec["source"])
        boxes = [dict(box, keys={0: box["keys"][min(box["keys"])]}, moves=False) for box in spec["boxes"]]
        plan = self._plan(None, [stamp, "still"], boxes)
        self.parts, self.number = len(plan), 0

        # The model works on clips, so the picture becomes a short one that stands still.
        share = min(1.0, LARGEST_STILL / max(width, height))
        small = media.resize(picture, max(int(width * share) // 2 * 2, 32), max(int(height * share) // 2 * 2, 32))
        still = media.Clip(str(self._temp("still.mp4")), small.shape[1], small.shape[0], STILL_FRAMES, 24.0)
        self.progress.total = STILL_FRAMES * 2 + sum(self._weight(kind, still) for kind, key, _ in plan if not self.work.part(key, ".png").is_file())
        if any(not self.work.part(key, ".png").is_file() for _, key, _ in plan):
            self._stand_still(small, still.path)
        room, refined = self._refine(still, plan, still=True)
        self.progress.step(STILL_FRAMES, stage="Saving", detail="", part=None)
        out = (media.read_image(room) if room else picture).astype(np.float32)
        layer = areas.Layer(width, height, out.shape[1], out.shape[0])
        for box, part in refined:
            layer.lay(out, recipes.thing_boxes(width, height, 1, box), 0, media.read_image(part))
        out = out.round().clip(0, 255).astype(np.uint8)
        if spec["faithful"]:
            out, kept = faithful.picture(out, picture)
            self._count_kept(kept, width, height, [(box, recipes.thing_boxes(width, height, 1, box)) for box, _ in refined])
            self._tell_kept()
        if spec["skin"]:
            self.progress.change(stage="Real skin", detail="Laying it on the faces")
            out, self.skinned = skin.on_picture(out, spec["skin"])
            if not self.skinned and spec["mode"] == "skin":
                raise UserError(skin.NO_FACE)
            self._tell_no_face()
        self.check()
        saved = media.save_image(out, self._free(Path(spec["output"]), self._name(), ".png"), self._comment)
        return {"files": [saved], "before": spec["source"], "kind": "image", "width": out.shape[1], "height": out.shape[0], "hdr": False,
                "playable": True, "spots": [recipes.spots(width, height, 1, box) for box in boxes], "skin": bool(self.skinned), "note": " ".join(self.notes) or None}

    @staticmethod
    def _stand_still(picture, target):
        with media.Writer(target, picture.shape[1], picture.shape[0], 24.0, crf=4) as writer:
            for _ in range(STILL_FRAMES):
                writer.write(picture)

    # ---- the result ----

    def _name(self):
        stem = os.path.splitext(os.path.basename(self.spec["source"]))[0]
        stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", stem).strip(" .")[:80] or "video"
        end = {"upscale": self.spec["size"], "objects": "objects", "hdr": f"{self.spec['size']}_hdr", "taomate": f"{self.spec['size']}_taomate", "skin": "skin"}[self.spec["mode"]]
        return f"{stem}_{end}{'_skin' if self.spec['skin'] and self.spec['mode'] != 'skin' else ''}"

    @staticmethod
    def _free(folder, name, suffix=".mp4"):
        """A name nobody uses yet: nothing is ever overwritten."""
        file, number = folder / f"{name}{suffix}", 2
        while file.exists():
            file, number = folder / f"{name} ({number}){suffix}", number + 1
        return str(file)

    def _result(self, files, before, spots):
        if self.followed:
            skin.tidy(self.work.path("skin"), self.followed)
        clip = media.probe(files[0])
        return {"files": files, "before": before, "kind": "video", "width": clip.width, "height": clip.height, "hdr": clip.hdr,
                "playable": media.playable(clip), "spots": spots, "skin": bool(self.skinned), "note": " ".join(self.notes) or None}
