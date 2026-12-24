"""Listed clips as a training dataset: <prefix>_0001.mp4 with its caption beside it as <prefix>_0001.txt, and so on.

caption(), next_number(), prefix_problem()    what the files hold and are called (no Qt)
copies()                                      whether a clip can be copied without re-encoding
DatasetRun                                    writes the clips in the background

A program that reads such a folder decodes every frame in a file and knows nothing of edit lists: a frame that is
only hidden would be trained. So a clip is copied under stricter rules than in the clip list's own export, and
the copy is looked at before it gets its name.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, replace

import numpy as np

from .cliplist import ClipEntry, entry_settings, shared_repair
from .export import (COPYABLE_AUDIO_IN_MP4, FRAMES_OFF_PREFIX, ExportJob, ExportSettings, build_command, copies_sound,
                     count_frames, end_keyframe, ends_with_video, has_extra_frame, lacks_pts, make_export_job)
from .filesrun import FilesRun, discard, make_partial, rename_new
from .mp4edit import shown_times
from .probe import VideoInfo

DIGITS = 4                # at least that many in a file's number
MAX_PREFIX = 150          # characters (a file name has room for about 250)
SOUND_AHEAD = 0.05       # seconds a copy's sound may start before its picture: a packet or two
BAD_CHARS = '<>:"/\\|?*'
_DEVICES = {"con", "prn", "aux", "nul", "conin$", "conout$",
            *(f"{port}{n}" for port in ("com", "lpt") for n in "123456789¹²³")}


# ------------------------------------------------------------------ captions
def one_line(text: str) -> str:
    """A note as a caption takes it: line breaks become spaces."""
    return " ".join(t for line in text.splitlines() if (t := line.strip()))


def caption(trigger: str, note: str) -> str:
    """The trigger text, then the clip's note ("" when there is neither)."""
    trigger, note = one_line(trigger), one_line(note)
    if not trigger or not note:
        return trigger or note
    return trigger + (" " if trigger[-1] in ".,;:!?" else ", ") + note


# ------------------------------------------------------------------ names
def _is_device(name: str) -> bool:
    """Whether Windows takes a file name for a device: what stands before its first dot counts."""
    return name.split(".")[0].rstrip().lower() in _DEVICES


def prefix_problem(prefix: str) -> str:
    """Why this can't be the start of the file names ("" when it can)."""
    if not prefix.strip():
        return "Type a name prefix."
    if any(c in BAD_CHARS or ord(c) < 32 or ord(c) == 127 for c in prefix):
        return "The name prefix can't contain any of these characters:  " + "  ".join(BAD_CHARS)
    if prefix != prefix.strip():
        return "The name prefix can't start or end with a space."
    if prefix.endswith("."):
        return "The name prefix can't end with a dot."
    if _is_device(prefix):
        return "Windows keeps this name for a device. Choose another name prefix."
    if len(prefix) > MAX_PREFIX:
        return f"The name prefix is too long ({MAX_PREFIX} characters at most)."
    return ""


def usable_prefix(name: str) -> str:
    """A video's name (without extension) made fit for a prefix."""
    p = "".join("_" if c in BAD_CHARS or ord(c) < 32 or ord(c) == 127 else c for c in name)
    p = p[:MAX_PREFIX - 1].rstrip(" .").lstrip()
    return "_" + p if _is_device(p) else p or "clip"


def next_number(names, prefix: str) -> int:
    """One above the highest number any of these names has after the prefix, whatever its extension and letter
    case: an image counts too, and a gap isn't filled."""
    start = prefix.lower() + "_"
    found = (re.match(r"([0-9]+)(?:\.|$)", low[len(start):])
             for low in (str(n).lower() for n in names) if low.startswith(start))
    return max((int(m[1]) for m in found if m), default=0) + 1


def file_stem(prefix: str, number: int) -> str:
    return f"{prefix}_{number:0{DIGITS}d}"


def folder_names(folder: str) -> list[str]:
    """What is in the folder; nothing when it doesn't exist yet."""
    try:
        return os.listdir(folder)
    except FileNotFoundError:
        return []


# ------------------------------------------------------------------ copy or re-encode
def copies(info: VideoInfo, e: ClipEntry, base: ExportSettings) -> bool:
    """Whether a clip may be copied into an MP4 that holds its frames and no others (entry_settings tells whether
    it can be cut without re-encoding at all)."""
    container = info.container.split(",")
    if info.codec not in ("h264", "hevc", "av1"):
        return False
    if base.audio != "none" and info.has_audio and not copies_sound(info, replace(base, audio="copy")):
        return False
    if e.rotation or e.hflip or info.rotation or info.mirrored:     # (many readers ignore the flag)
        return False
    if lacks_pts(info) or "avi" in container or "asf" in container:
        return False
    if has_extra_frame(info, e.end):
        return False
    # Frames shown before the In keyframe but stored after it would come along, and can't be decoded.
    return info.keyframe_at(e.start) not in info.open_cuts


ONLY_TRACKS = ["-map_metadata", "-1", "-map_chapters", "-1", "-write_tmcd", "0"]   # (each can become a track)


def dataset_command(cmd: list[str], partial: str) -> list[str]:
    """An export command that writes an MP4 with nothing but its picture and sound to `partial` (whose name
    doesn't say what it is)."""
    return [*cmd[:-1], *ONLY_TRACKS, "-f", "mp4", os.path.abspath(partial)]


def copy_command(info: VideoInfo, e: ClipEntry, s: ExportSettings, partial: str) -> list[str]:
    """The clip list's lossless cut, of the first picture and sound track alone."""
    cmd = build_command(info, e.start, e.end, partial + ".mp4", s)
    i = cmd.index("-map")
    sound = ["-map", "0:a:0"] if info.has_audio and s.audio != "none" else ["-an"]
    tag = ["-tag:v", "hvc1"] if info.codec == "hevc" else []
    return dataset_command([*cmd[:i], "-map", "0:v:0", *sound, *cmd[i + 2:-1], *tag, ""], partial)


def without_hidden_start(info: VideoInfo) -> VideoInfo:
    """The video as an encode takes it. In a video whose edit list hides the frames before its start (trimmed on a
    phone) the first keyframe is one of those, and a clip from its first seconds would be counted from there: it
    would begin that much late."""
    keys = [k for k in info.keyframes if k > info.start_time - info.frame_duration / 2]
    return info if len(keys) == len(info.keyframes) else replace(info, keyframes=keys)


def copy_is_clean(path: str, info: VideoInfo, e: ClipEntry) -> bool:
    """Whether a finished copy holds the clip's frames and nothing else: it starts with the In keyframe, ends with
    the last frame before Out, and hides nothing. Its sound starts with the picture: a copy from a TS can bring some
    from before In, and a reader without edit lists would have all of it that much out of step."""
    try:
        times, seen, starts_on_key, wait = shown_times(path)
    except Exception:  # noqa: BLE001 - not the kind of file expected: encode it
        return False
    if not starts_on_key or not seen.all() or times[0] > times.min():
        return False
    # (with B-frames both have the frames that are decoded ahead in them, which is no difference)
    if wait - times.min() > SOUND_AHEAD:
        return False
    if e.out_frames and len(times) != e.out_frames:
        return False
    k = info.keyframe_at(e.start)
    start = max(e.start, info.start_time) if k is None else k
    length, fd = float(np.ptp(times)), info.frame_duration
    if ends_with_video(info, e.end) and info.last_pts is not None:
        return abs(length - (info.last_pts - start)) < fd / 2
    end = info.end_time if ends_with_video(info, e.end) else end_keyframe(info, e.end) or e.end
    # (the last frame is one before the end. A video with uneven frame times can have a longer step there: then
    # the clip is encoded, which is never wrong)
    return -1.5 * fd < length - (end - start) < -min(info.keyframe_tolerance, fd / 2)


# ------------------------------------------------------------------ the run
@dataclass(eq=False)
class DatasetItem:
    """One clip to write: its video, the listed clip (a copy: the list goes on without the run) and its caption."""
    info: VideoInfo
    entry: ClipEntry
    text: str


class DatasetRun(FilesRun):
    """Writes the clips and their captions into out_dir, which exists. The encode settings are Quick export's."""

    def __init__(self, items: list[DatasetItem], out_dir: str, prefix: str, base: ExportSettings,
                 allow_lossless: bool, parent=None):
        super().__init__(items, out_dir, parent)
        self.prefix = prefix
        self.base = replace(base)
        self.allow_lossless = allow_lossless
        self._partial = ""
        self._number = 0
        self._repair_reuse = None      # (as BatchExport has it: the remap tables are built once)
        self.copied = 0                # clips copied without re-encoding
        self.warned = 0                # clips saved without their exact frame count
        self.first_warning = ""

    def _begin(self, it: DatasetItem):
        self._number = 0
        while True:
            # (always further on: the listing of a network folder can be older than a file that is in the way)
            self._number = max(next_number(os.listdir(self.out_dir), self.prefix), self._number + 1)
            name = file_stem(self.prefix, self._number) + ".mp4"
            try:
                self._partial = make_partial(os.path.join(self.out_dir, name))
                break
            except FileExistsError:   # (another program was faster)
                continue
        s = entry_settings(it.info, it.entry, self.base, self.allow_lossless and copies(it.info, it.entry, self.base))
        return name, self._job_for(it, s)

    def _job_for(self, it: DatasetItem, s: ExportSettings):
        info, e = it.info, it.entry
        if s.mode == "lossless":
            job = ExportJob(copy_command(info, e, s, self._partial), e.end - e.start, self)
        else:
            s.repair, self._repair_reuse = shared_repair(self._repair_reuse, info, e, s.repair)
            job = make_export_job(without_hidden_start(info), e.start, e.end, self._partial, s, self)
            if isinstance(job, ExportJob):
                job.cmds = [dataset_command(c, self._partial) for c in job.cmds]
                job.cmd = job.cmds[0]
            else:                      # (the piped job: decoder and encoder)
                job.attempts = [(dec, dataset_command(enc, self._partial)) for dec, enc in job.attempts]
                job.cmd = job.attempts[0]
        job.is_copy = s.mode == "lossless"
        return job

    def _encode(self, it: DatasetItem, **changes):
        """The job that encodes a clip whose copy came to nothing (ffmpeg writes over the copy)."""
        return self._job_for(it, entry_settings(it.info, it.entry, replace(self.base, **changes), False))

    def _instead(self, it: DatasetItem, job):
        if not job.is_copy:
            return None
        # (the sound can be what the MP4 refused, so it isn't copied again)
        return self._encode(it, **({"audio": "aac"} if self.base.audio == "copy" else {}))

    def _complete(self, it: DatasetItem, job):
        if job.is_copy and not copy_is_clean(self._partial, it.info, it.entry):
            return self._encode(it)
        if not count_frames(self._partial):
            raise ValueError("The finished clip holds no picture.")
        name = self._take_name(it.text)
        self._partial = ""
        self.copied += job.is_copy
        if FRAMES_OFF_PREFIX in job.warning:
            self.warned += 1
            self.first_warning = self.first_warning or f"{name}: {job.warning}"
        return name

    def _take_name(self, text: str) -> str:
        """Give the finished clip and its caption their names: the number the clip was begun with, or the next one
        when something has taken that meanwhile."""
        own = os.path.basename(self._partial)
        number = self._number
        while True:
            others = [n for n in os.listdir(self.out_dir) if n != own]
            low = file_stem(self.prefix, number).lower()
            if any(n.lower() == low or n.lower().startswith(low + ".") for n in others):
                number = max(next_number(others, self.prefix), number + 1)
            base = os.path.join(self.out_dir, file_stem(self.prefix, number))
            try:
                if text:
                    _write_caption(base + ".txt", text)
                try:
                    rename_new(self._partial, base + ".mp4")
                except BaseException:
                    if text:
                        discard(base + ".txt")
                    raise
                return os.path.basename(base) + ".mp4"
            except FileExistsError:
                number += 1

    def _clean(self):
        if self._partial:
            discard(self._partial)
            self._partial = ""

    def _end_run(self):
        self._repair_reuse = None      # (frees the remap tables)


def _write_caption(path: str, text: str):
    """UTF-8, no line break at the end. FileExistsError when there is a file of that name; when the text can't be
    written, no file is left."""
    data = text.encode("utf-8", "replace")
    f = open(path, "xb")
    try:
        with f:
            f.write(data)
    except BaseException:
        discard(path)
        raise
