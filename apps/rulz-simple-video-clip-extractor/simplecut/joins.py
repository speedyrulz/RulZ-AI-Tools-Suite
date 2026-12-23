"""Recordings joined into one file: finding the joins, and a copy with one continuous clock.

Joining recordings by simply appending them (a .ts, .m2ts, .mpg or .vob made that way) leaves the
clock of the stream jumping at every join: it starts over, or is far ahead. Players cope, but a
frame-accurate editor can't: some pictures sit at a time that is not theirs, the exporter finds a
hole where there is none, and clips lose frames.

This module reads every packet's times once (listing), splits the file into its parts (plan), and
builds the ffmpeg command that copies the streams into a Matroska file with every part moved
behind the one before (command). Plain `ffmpeg -i joined -c copy` is not enough: it corrects some
jumps by itself and not others (a picture 2.9 s out of place, holes of 3 s that aren't there). The
shift of a part is the same for the picture and the sound, which keeps them in sync.

No widgets here: a worker thread can run all of it.
"""
from __future__ import annotations

import bisect
import glob
import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from typing import NamedTuple

from .export import command_text, unique_path
from .probe import JOIN_AHEAD as AHEAD_JUMP, JOIN_BACK as BACK_JUMP, _run, each_line

# A step in a track's clock that starts a new part: back by more than BACK_JUMP, or ahead by more
# than AHEAD_JUMP (seconds). probe.py notes the same jumps when it scans the keyframes, so it can say
# whether a file is worth looking at before this reads all of it. Ordinary reordering of B-frames
# never steps back by 0.1 s in the dts.
# A sound track that jumps ahead by more than AHEAD_JUMP inside a part (a long silence) is safe to place
# when it lands within NEAR seconds of the picture's time.
NEAR = 5.0
# Sound may be stored after the picture of the part before it, or before the last picture of the part
# it belongs to: the part before is a candidate while the picture has moved on less than LAG seconds.
LAG = 2.0
# and at least for this many packets of the track (the demuxer may hold back its last ones).
HELD_BACK = 20
HELD_PICTURES = 15
# ... and the most sound packets it holds back at once (one .ts packet group has up to about 7).
HELD_SOUND = 8
# Sound goes on through a hole in the picture when it has packets at least this often (seconds); a hole
# longer than MAX_HOLE seconds is a join whatever the sound does.
SOUND_HOLE = 1.5
MAX_HOLE = 3600.0
# The tag a copy carries, to tell it from a file that merely has the same name (see fingerprint). Clips cut
# from the copy inherit it, so it must not give away the original's name.
TAG = "SIMPLECUT_FIXED_COPY"
# listing() and plan() ask `cancelled` every this many packets.
CHECK_EVERY = 4096

# Where a recording was cut off, the sound packets around the join may be fragments. ffmpeg can't write those of
# an AAC track into Matroska and gives up: then these are left out (from this many packets before the new
# part's first one, to this many after: the parser may need several packets to find its feet again, up to 7 were
# seen; also the last ones of the track).
FRAGMENTS = (4, 8)

# How far ffmpeg and ffprobe look for tracks: sound may start late in the first recording, or only in the
# second, and a track found too late has no format (or is missed). And no guessing that a clock which
# starts over has rolled over: the two programs don't guess alike. The same options for both, so that
# they number the tracks alike and read the same times.
LOOK = ["-probesize", "200M", "-analyzeduration", "120M", "-correct_ts_overflow", "0"]
# The clock of these files has 33 bits at 90 kHz: it rolls over after this many seconds (26.5 hours).
ROLLOVER = 2 ** 33 / 90000

# Longest command line handed to ffmpeg (Windows refuses 32,767 characters). A file with so many
# joins that it doesn't fit is left alone.
MAX_COMMAND_CHARS = 30000
# Sound that Matroska can't store as it is: DVD and Blu-ray PCM (big-endian, own packing).
PCM_REPLACED = ("pcm_dvd", "pcm_bluray")
# Copy and original may differ this much in length where a track was converted (seconds).
LENGTH_TOLERANCE = 0.1
# ... and a picture this much off its planned time (Matroska keeps whole milliseconds), or a packet of
# sound: where the file's own sound overlaps itself by less than BACK_JUMP, ffmpeg moves it along.
PICTURE_TOLERANCE = 0.005
SOUND_TOLERANCE = BACK_JUMP
# A recording cut off at its start begins with pictures that refer to missing ones; their times are jumbled in
# the file and ffmpeg puts them in order. So the first ROUGH pictures of a part may be off by this much.
ROUGH = 10
ROUGH_TOLERANCE = 0.15


class Cancelled(Exception):
    """The job was cancelled (its `cancelled` callable said so): the caller drops the answer."""


class Packet(NamedTuple):
    """One packet of a listing: times in seconds, None where the file has none."""
    kind: str                  # "video" or "audio"
    stream: int                # the stream's index in the file
    pts: float | None
    dts: float | None
    duration: float


@dataclass(frozen=True)
class Track:
    """A sound track of the file, as far as the copy needs to know."""
    index: int
    codec: str
    sample_fmt: str = ""
    bits: int = 0              # bits per sample ffprobe reports (0: not given)

    @property
    def converted_to(self) -> str | None:
        """The PCM codec this track is converted to (lossless, a little larger), or None when it is
        copied as it is. 16-bit sound stays 16-bit; 20- and 24-bit sound gets 24."""
        if self.codec not in PCM_REPLACED:
            return None
        bits = self.bits or (16 if self.sample_fmt in ("s16", "s16p") else 24)
        return "pcm_s16le" if bits == 16 else "pcm_s24le"


@dataclass
class Plan:
    """What a joined file is made of, and what the copy has to do about it.

    runs: per stream, [(number of the packet the part starts at, seconds to add to its times)],
    counts and times: per stream, how many packets it has and when each will be in the copy (to check the
    copy against), duration: how long the copy will be."""
    runs: dict[int, list[tuple[int, float]]]
    duration: float
    video: int | None                       # stream index of the first picture track
    sound: list[int]                        # stream indexes of the sound tracks, in the copy's order
    counts: dict[int, int] = field(default_factory=dict)
    tracks: dict[int, Track] = field(default_factory=dict)   # the sound tracks' details (see inspect)
    extra_tracks: int = 0                   # tracks of the file the copy leaves out (subtitles, data, ...)
    unsure: bool = False                    # a sound track could not be placed safely: no copy is made
    # pictures whose pts ffmpeg makes up from the next part's clock: (packet number, seconds to add to it)
    wrong_pts: list[tuple[int, float]] = field(default_factory=list)
    pauses: bool = False                    # a part ends at a step ahead: it could be a pause, not a join
    rollovers: int = 0                      # boundaries where the clock merely rolled over: no join
    # per stream, the time (pts) every packet should have in the copy; None where the file gives none
    times: dict[int, list[float | None]] = field(default_factory=dict)
    source: str = ""                        # the file's fingerprint, written into the copy (see command)
    existing: str | None = None             # an earlier copy of this file next to it (see find_copy)
    existing_state: tuple[int, int] | None = None

    @property
    def parts(self) -> int:
        """How many recordings the file is made of (1: its clock is continuous)."""
        return max((len(r) for r in self.runs.values()), default=1) - self.rollovers


    def fragments(self, stream: int) -> list[int]:
        """The packets of an AAC track that may be fragments of a recording cut off (see FRAGMENTS)."""
        track = self.tracks.get(stream)
        if track is None or track.codec != "aac":
            return []
        before, after = FRAGMENTS
        ends = [first for first, _ in self.runs.get(stream, [])[1:]] + [self.counts[stream]]
        return sorted({k for first in ends
                       for k in range(max(0, first - before), min(self.counts[stream], first + after))})


# --------------------------------------------------------------------------- reading the file
def _number(text: str) -> float | None:
    return float(text) if text not in ("", "N/A") else None


def listing(path: str, on_start=None, cancelled=None) -> list[Packet]:
    """The times of every packet of the first picture track and of all sound tracks, in file order.
    -fflags +genpts fills in pts that the file doesn't store. on_start(proc) lets another thread kill
    the scan (it then raises RuntimeError, as any ffprobe failure does); cancelled() is asked every
    CHECK_EVERY lines of the answer, and True raises Cancelled."""
    out = _run(["ffprobe", "-v", "error", *LOOK, "-fflags", "+genpts", "-show_entries",
                "packet=codec_type,stream_index,pts_time,dts_time,duration_time", "-of", "csv=p=0", path],
               on_start)
    rows: list[Packet] = []
    durations: dict[str, float] = {}     # (nearly all the same: one number for them, not one per packet)
    for n, line in enumerate(each_line(out)):
        if cancelled is not None and n % CHECK_EVERY == 0 and cancelled():
            raise Cancelled
        p = line.strip().split(",")
        if len(p) >= 5 and p[0] in ("video", "audio") and p[1].isdigit():
            pts = _number(p[2])
            duration = durations.setdefault(p[4], _number(p[4]) or 0.0)
            # (one "video" and one "audio" for all rows, not a string per packet)
            rows.append(Packet("video" if p[0] == "video" else "audio", int(p[1]), pts,
                               pts if p[3] == p[2] else _number(p[3]), duration))
    del out
    first_video = min((r.stream for r in rows if r.kind == "video"), default=None)
    return [r for r in rows if r.kind == "audio" or r.stream == first_video]


def inspect(path: str, on_start=None) -> tuple[dict[int, Track], int]:
    """The sound tracks of the file by stream index, and how many other tracks there are besides the
    first picture track (a second picture, subtitles, data): the copy keeps neither of those."""
    info = json.loads(_run(["ffprobe", "-v", "error", *LOOK, "-print_format", "json", "-show_streams", path],
                           on_start))
    tracks: dict[int, Track] = {}
    others = 0
    video_seen = False
    for s in info.get("streams", []):
        kind, index = s.get("codec_type"), int(s.get("index", 0))
        if kind == "audio":
            try:
                bits = int(s.get("bits_per_raw_sample") or 0)
            except ValueError:
                bits = 0
            tracks[index] = Track(index, s.get("codec_name", ""), s.get("sample_fmt", "") or "", bits)
        elif kind == "video" and not video_seen:
            video_seen = True
        else:
            others += 1
    return tracks, others


# --------------------------------------------------------------------------- finding the parts
def plan(rows: list[Packet], cancelled=None) -> Plan:
    """Split the packets of a listing into recordings (parts) and work out one shift per part.

    The picture track is the master. A part ends where its clock steps back by more than BACK_JUMP or
    ahead by more than AHEAD_JUMP, unless sound goes on through the step (then the picture has a real
    gap, the recording goes on). Sound and picture of one recording are not stored in step, so where each
    sound track changes over to the next part is looked for around the picture's boundary (_sound_parts).
    A track that can't be placed safely sets `unsure`. The shift of a
    part puts its first picture or sound behind the end of what the same track had before, and the same
    shift applies to the picture and the sound of the part: that keeps them in sync."""
    kinds = {r.stream: r.kind for r in rows}
    video = min((s for s, k in kinds.items() if k == "video"), default=None)
    # The time of a packet is its dts, or its pts in a track that stores no dts at all. A track that
    # has some but not all (a Matroska copy: the first packets have none) must not mix the two: the
    # pts of reordered pictures steps back by more than a jump.
    stored = {r.stream for r in rows if r.dts is not None}

    def when(r: Packet) -> float | None:
        return r.dts if r.stream in stored else r.pts

    # --- the picture's parts
    pics = [(i, when(r)) for i, r in enumerate(rows) if r.stream == video and when(r) is not None]
    part_of: list[int] = []          # per picture packet with a time: its part
    first_at: list[float] = []       # per part: its first picture time, the last one,
    last_at: list[float] = []
    starts: list[int] = []           # and the number of its first picture packet
    pauses = False
    rollovers = 0
    sounds: dict[int, list] = {}     # (filled when a step ahead needs it)
    part = -1
    for n, (i, t) in enumerate(pics):
        if cancelled is not None and n % CHECK_EVERY == 0 and cancelled():
            raise Cancelled
        new = n == 0
        if n:
            step = t - pics[n - 1][1]
            if step < -BACK_JUMP:
                new = True
                rollovers += -1.0 < step + ROLLOVER < AHEAD_JUMP
            elif step > AHEAD_JUMP and not _sound_goes_on(rows, pics[n - 1], (i, t), when, sounds):
                new = pauses = True
        if new:
            part += 1
            first_at.append(t)
            last_at.append(t)
            starts.append(n)
        last_at[part] = t
        part_of.append(part)

    # --- every packet's part
    number: dict[int, int] = {}      # stream -> packets seen
    own: dict[int, int] = {}         # stream -> the part it is in
    last: dict[int, float] = {}      # sound stream -> its last time
    runs: dict[int, list[tuple[int, int]]] = {}    # stream -> [(first packet number, part)]
    # part -> stream -> [first pts, last pts + duration, first dts, last dts + duration]
    span: dict[int, dict[int, list[float]]] = {}
    sound_part = _sound_parts(rows, when, video, pics, first_at, last_at, starts, cancelled)
    seen = 0                         # picture packets with a time seen so far
    now: float | None = None         # the picture's time now
    unsure = False
    wrong_pts: list[tuple[int, float]] = []
    part_at: list[int] = []          # per packet, its part
    for index, row in enumerate(rows):
        if cancelled is not None and index % CHECK_EVERY == 0 and cancelled():
            raise Cancelled
        s = row.stream
        k = number.get(s, 0)
        number[s] = k + 1
        current = part_of[seen - 1] if seen else 0
        t = when(row)
        if s == video:
            if seen < len(pics) and pics[seen][0] == index:     # (it has a time)
                current = part_of[seen]
                seen, now = seen + 1, t
            epoch = current
        else:
            epoch = sound_part.get(index, own.get(s, 0))
            if t is not None and now is not None:
                before = last.get(s)
                if before is not None and own.get(s) == epoch:
                    step = t - before
                    if step < -BACK_JUMP or (step > AHEAD_JUMP and abs(t - now) > NEAR):
                        unsure = True
            if t is not None:
                last[s] = t
        if s not in own:
            runs[s] = [(k, epoch)]
        elif epoch != own[s]:
            runs[s].append((k, epoch))
        own[s] = epoch
        part_at.append(epoch)
        if t is None:
            continue
        pts = row.pts if row.pts is not None else t
        if s == video and (pts < t - 0.05 or pts > last_at[epoch] + NEAR):
            # The file gives the last picture of the part no pts, and ffmpeg made one up from the next
            # part's clock: it comes after all the others of its part.
            made_up = pts
            pts = last_at[epoch] + row.duration
            wrong_pts.append((k, pts - made_up))
        a = span.setdefault(epoch, {}).setdefault(s, [pts, pts + row.duration, t, t + row.duration])
        a[0] = min(a[0], pts)
        a[1] = max(a[1], pts + row.duration)
        a[2] = min(a[2], t)
        a[3] = max(a[3], t + row.duration)
    if rollovers and part > rollovers:
        unsure = True           # (ffmpeg goes on counting after a rollover, ffprobe starts over)
    shift, end = _shifts(span)
    times: dict[int, list[float | None]] = {}
    for row, epoch in zip(rows, part_at):
        x = row.pts if row.pts is not None else when(row)
        times.setdefault(row.stream, []).append(None if x is None else x + shift.get(epoch, 0.0))
    for k, seconds in wrong_pts:
        times[video][k] += seconds
    return Plan(runs={s: [(k, shift.get(e, 0.0)) for k, e in r] for s, r in runs.items()},
                duration=max((x[0] for x in end.values()), default=0.0),
                video=video, sound=sorted(s for s, k in kinds.items() if k == "audio"),
                counts=dict(number), unsure=unsure, pauses=pauses, wrong_pts=wrong_pts,
                rollovers=rollovers, times=times)


def _sound_goes_on(rows, before, after, when, cache: dict) -> bool:
    """Whether sound runs through a step ahead of the picture's clock: a hole in the picture (the camera
    was covered, the signal lost), not a new recording. One sound track has packets at least every
    SOUND_HOLE seconds from 1 s after the picture stopped to 1 s before it goes on. (Where the packets sit
    in the file doesn't tell: a muxer may write the sound of the whole hole before the last picture
    in front of it.)"""
    if not cache:
        # per track, the stretches between two steps back of its clock: [first row, times]. Sound of another
        # recording, whose clock happens to run through the same times, must not count.
        for i, r in enumerate(rows):
            x = when(r)
            if r.kind == "audio" and x is not None:
                stretches = cache.setdefault(r.stream, [])
                if not stretches or x < stretches[-1][1][-1] - BACK_JUMP:
                    stretches.append([i, []])
                stretches[-1][1].append(x)
        for stretches in cache.values():
            for _, times in stretches:
                times.sort()
        cache[-1] = []
    low, high = before[1] + 1.0, after[1] - 1.0
    if high - low > MAX_HOLE:
        return False
    for stretches in cache.values():
        # (the stretch this spot of the file is in)
        times = next((x for row, x in reversed(stretches) if row <= after[0]), [])
        at = low
        while times:
            k = bisect.bisect_left(times, at)
            if k == len(times) or times[k] > at + SOUND_HOLE:
                break
            at = times[k] + SOUND_HOLE
            if at >= high:
                return True
    return False


def _sound_parts(rows, when, video, pics, first_at, last_at, starts, cancelled=None) -> dict[int, int]:
    """The part of every sound packet that has a time, by row number.

    At each boundary of the picture, a track changes over where its own clock jumps, if it does so near
    there (sound may lag behind the picture in the file, or come before it). If its clock doesn't jump, its
    sound ended early or the next part's starts late: then it changes over at the first packet behind the
    new part's first picture, or a little before, where its time jumps from near the old to near the new."""
    tracks: dict[int, list[tuple[int, float]]] = {}
    for i, r in enumerate(rows):
        t = when(r)
        if r.stream != video and t is not None:
            tracks.setdefault(r.stream, []).append((i, t))
    found: dict[int, int] = {}
    for packets in tracks.values():
        if cancelled is not None and cancelled():
            raise Cancelled
        where = [i for i, _ in packets]
        change = [0]                              # per part: the track's first packet of it
        for j in range(1, len(starts)):
            first, old_time, new_time = starts[j], last_at[j - 1], first_at[j]
            join = bisect.bisect_left(where, pics[first][0])          # the first packet behind the new picture
            low = max(change[-1], bisect.bisect_left(where, pics[max(0, first - 2)][0]))
            stop = first                          # the picture LAG seconds into the part, or at the next boundary
            limit = starts[j + 1] - 2 if j + 1 < len(starts) else len(pics)
            while stop < limit and pics[stop][1] < new_time + LAG:
                stop += 1
            end = bisect.bisect_left(where, pics[stop][0]) if stop < len(pics) else len(packets)
            if stop < limit:
                end = max(end, min(join + HELD_BACK, bisect.bisect_left(where, pics[limit][0])
                                   if limit < len(pics) else len(packets)))
            at = None

            def jumps_from(begin):
                return [k for k in range(max(begin, 1), end)
                        if not -BACK_JUMP <= packets[k][1] - packets[k - 1][1] <= AHEAD_JUMP]
            jumps = jumps_from(low)
            if not jumps:
                # (the demuxer may hold back more than two of the old pictures while it hands out the new sound)
                held = pics[max(starts[j - 1], first - HELD_PICTURES)][0]
                early = bisect.bisect_left(where, held)
                # (only where the clock starts over or the new one begins: sound that comes back after a
                # silence just before the join is still the old part's)
                jumps = [k for k in jumps_from(max(change[-1] + 1, early))
                         if packets[k][1] < packets[k - 1][1]
                         or abs(packets[k][1] - new_time) < abs(packets[k][1] - old_time)]
                if early == 0:
                    low = 0
            if low == 0 and end and abs(packets[0][1] - new_time) < abs(packets[0][1] - old_time):
                jumps.insert(0, 0)                # (no sound before: its first packet is the new part's)
            if jumps:
                at = min(jumps, key=lambda k: abs(packets[k][1] - new_time))
            else:
                for k in range(max(low, 1), join):
                    t = packets[k][1]
                    if abs(t - packets[k - 1][1]) > BACK_JUMP and abs(t - new_time) < abs(t - old_time):
                        at = k
                        break
            change.append(max(change[-1], join if at is None else at))
        change.append(len(packets))
        runs = [[p, a, b] for p, (a, b) in enumerate(zip(change, change[1:])) if b > a]
        # The demuxer holds a track's last packets back until the track goes on, which may be well into a
        # later part: a few packets that continue the sound before them, with a break (or nothing) behind them.
        for n in range(1, len(runs)):
            k, stop = runs[n][1], runs[n][2]
            while k < stop and abs(packets[k][1] - packets[k - 1][1]) <= BACK_JUMP:
                k += 1
            if k - runs[n][1] <= HELD_SOUND:
                runs[n][1] = k
                runs[n - 1][2] = max(runs[n - 1][2], k)
        for p, a, b in runs:
            for k in range(a, b):
                found[where[k]] = p
    return found


def _shifts(span: dict[int, dict[int, list[float]]]) -> tuple[dict[int, float], dict[int, tuple[float, float]]]:
    """The seconds to add to each part (epoch), and per stream where it ends then (pts, dts)."""
    shift: dict[int, float] = {}
    end: dict[int, tuple[float, float]] = {}
    for epoch in sorted(span):
        parts = span[epoch]
        if not end:
            shift[epoch] = -min(min(a[0], a[2]) for a in parts.values())    # the first part starts at 0
        else:
            # behind what the same track had before (picture by pts, and dts by dts), at least
            wanted = [x for s, a in parts.items() if s in end for x in (end[s][0] - a[0], end[s][1] - a[2])]
            if wanted:
                shift[epoch] = max(wanted)
            else:   # a part of tracks that had none before: behind everything so far
                shift[epoch] = (max(x for v in end.values() for x in v)
                                - min(min(a[0], a[2]) for a in parts.values()))
        for s, a in parts.items():
            o = end.get(s, (-1e9, -1e9))
            end[s] = (max(o[0], a[1] + shift[epoch]), max(o[1], a[3] + shift[epoch]))
    return shift, end


def analyse(path: str, on_start=None, cancelled=None) -> Plan | None:
    """Read the file and plan its copy; None when it has no picture track. Also notes the file's
    fingerprint (the copy carries it as a tag) and an earlier copy of this file next to it."""
    rows = listing(path, on_start, cancelled)
    p = plan(rows, cancelled)
    if p.video is None:
        return None
    p.tracks, p.extra_tracks = inspect(path, on_start)
    for s in p.sound:
        # Matroska keeps one sample rate per AAC track: a part with another rate would play at a wrong pitch.
        if s in p.tracks and p.tracks[s].codec == "aac":
            paces = _paces(p.runs[s], p.times[s])
            if paces and max(paces) > 1.03 * min(paces):
                p.unsure = True
    try:
        p.source = fingerprint(path)
    except OSError:
        pass
    if p.parts > 1 and not p.unsure:
        note_copy(p, find_copy(path, p, on_start, cancelled))
    return p


def _paces(runs: list[tuple[int, float]], times: list[float | None]) -> list[float]:
    """Per part of a sound track, the seconds from one packet to the next (the median over stretches of up to 40,
    so that holes in the sound don't count). It tells the sample rate: ffprobe gives every part the first one's.
    Parts of fewer than 8 packets (0.2 s) tell nothing."""
    paces = []
    firsts = [k for k, _ in runs] + [len(times)]
    for a, b in zip(firsts, firsts[1:]):
        n = min(40, (b - a) // 2)
        steps = sorted(times[k + n] - times[k] for k in range(a, b - n)
                       if times[k] is not None and times[k + n] is not None) if n >= 4 else []
        if steps:
            paces.append(steps[len(steps) // 2] / n)
    return paces


def fingerprint(path: str) -> str:
    """Tells this file from others next to it: a hash of its name and size (not readable as either)."""
    text = f"{os.path.basename(path)}|{os.path.getsize(path)}"
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()[:24]


def copy_stem(path: str) -> str:
    """The name of the fixed copy of `path`, without a number or extension: 'a/clip.ts' -> 'a/clip (fixed)'."""
    return f"{os.path.splitext(path)[0]} (fixed)"


def note_copy(p: Plan, name: str | None):
    """Remember an earlier copy of the file, and what it looks like now."""
    p.existing, p.existing_state = name, _state(name)


def check_copy(p: Plan):
    """Forget the earlier copy if it was deleted or replaced since."""
    if p.existing is not None and (p.existing_state is None or _state(p.existing) != p.existing_state):
        note_copy(p, None)


def _state(name: str | None) -> tuple[int, int] | None:
    try:
        st = os.stat(name) if name else None
    except OSError:
        return None
    return None if st is None else (st.st_size, st.st_mtime_ns)


def find_copy(path: str, p: Plan, on_start=None, cancelled=None) -> str | None:
    """An earlier fixed copy of this very file next to it: a '<name> (fixed)*.mkv' that is not older than the
    file, carries the file's fingerprint (holiday.ts and holiday.mpg would share the name) and is as long as
    the copy will be (a clip cut from a copy inherits the fingerprint). ffprobe reads each candidate; one it
    can't read is passed over."""
    stem = copy_stem(path)
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return None
    for name in sorted(glob.glob(glob.escape(stem) + "*.mkv")):
        if cancelled is not None and cancelled():
            raise Cancelled
        rest = name[len(stem):-4]
        if ".partial" in rest or (rest and not (rest.startswith("_") and rest[1:].isdigit())):
            continue          # (a copy being written, or another file's name that merely starts like this one)
        try:
            if os.path.getmtime(name) < mtime:
                continue
            found = json.loads(_run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", name],
                                    on_start)).get("format", {})
            length = float(found.get("duration", 0))
        except (OSError, RuntimeError, ValueError):
            if cancelled is not None and cancelled():
                raise Cancelled
            continue
        tags = {k.upper(): v for k, v in found.get("tags", {}).items()}
        if p.source and tags.get(TAG) == p.source and abs(length - p.duration) < 0.5:
            return name
    return None


# --------------------------------------------------------------------------- the copy
def _seconds(x: float) -> str:
    """A shift as short as it can be written at the microsecond ('-1.4', not '-1.400000'): the
    command line has a length limit."""
    text = f"{x:.6f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def setts(runs: list[tuple[int, float]], wrong_pts: list[tuple[int, float]] = ()) -> str:
    """The setts bitstream filter that adds each part's shift to the packets of its stream (and
    corrects the pts of single packets, see Plan.wrong_pts): an expression on the packet number N. The ifs
    are nested as a balanced tree (as deep as the binary logarithm of the number of parts):
    ffmpeg refuses an expression nested about a hundred deep, which a
    chain of one if per join would reach. Commas in it are escaped for the filter parser."""
    def tree(runs, lo: int, hi: int) -> str:
        if lo == hi:
            return _seconds(runs[lo][1])
        mid = (lo + hi + 1) // 2
        return f"if(lt(N\\,{runs[mid][0]})\\,{tree(runs, lo, mid - 1)}\\,{tree(runs, mid, hi)})"
    dts = pts = tree(runs, 0, len(runs) - 1)
    if wrong_pts:
        steps = dict(runs)
        for k, seconds in wrong_pts:
            shift = runs[bisect.bisect_right(runs, k, key=lambda r: r[0]) - 1][1]
            steps[k] = shift + seconds
            steps.setdefault(k + 1, shift)
        steps = sorted(steps.items())
        pts = tree(steps, 0, len(steps) - 1)
    return f"setts=pts=PTS+({pts})/TB:dts=DTS+({dts})/TB"


def commands(path: str, out: str, p: Plan) -> list[list[str]]:
    """The command to make the copy with, and the one to try if ffmpeg fails at a fragment of sound."""
    cmds = [command(path, out, p)]
    if any(p.fragments(s) for s in p.sound):
        cmds.append(command(path, out, p, skip_fragments=True))
    return cmds


def command(path: str, out: str, p: Plan, skip_fragments: bool = False) -> list[str]:
    """ffmpeg arguments that copy the picture track and the sound tracks of `path` into the Matroska
    file `out`, every part behind the one before. -copyts keeps the file's own clock for setts to
    work on (without it ffmpeg corrects jumps its own way, and not all of them); -stats_period: with
    -copyts ffmpeg counts progress from its first report, so have that one early."""
    cmd = ["ffmpeg", "-y", "-hide_banner", "-nostats", "-stats_period", "0.1", "-progress", "pipe:1",
           "-copyts", *LOOK, "-fflags", "+genpts", "-i", path]
    for s in [p.video, *p.sound]:
        cmd += ["-map", f"0:{s}"]
    if p.source:
        cmd += ["-metadata", f"{TAG}={p.source}"]
    cmd += ["-c", "copy", "-copyinkf"]
    for k, s in enumerate(p.sound):
        track = p.tracks.get(s)
        if track is not None and track.converted_to:
            cmd += [f"-c:a:{k}", track.converted_to]
    cmd += ["-bsf:v:0", setts(p.runs[p.video], p.wrong_pts)]
    for k, s in enumerate(p.sound):
        skipped = p.fragments(s) if skip_fragments else []
        # (runs of packet numbers, as few terms as possible)
        spans = [[n, n] for n in skipped[:1]]
        for n in skipped[1:]:
            if n == spans[-1][1] + 1:
                spans[-1][1] = n
            else:
                spans.append([n, n])
        drop = "+".join(f"between(n\\,{a}\\,{b})" for a, b in spans)
        cmd += [f"-bsf:a:{k}", setts(p.runs[s]) + (f",noise=drop={drop}" if drop else "")]
    return cmd + [out]


def too_long(cmd: list[str]) -> bool:
    """Whether the command is longer than MAX_COMMAND_CHARS (with quotes and spaces)."""
    return len(command_text(cmd)) > MAX_COMMAND_CHARS


def compare(original: Plan, copy: list[Packet], cancelled=None) -> str:
    """What is wrong with a copy, given its listing: "" when it has the original's pictures and sound where
    they should be. The picture track and every copied sound track have as many packets as the original's (less
    the fragments, where those were left out), each at its planned time; a converted track (other packets)
    has sound wherever the original has. Only the pts count: a Matroska file has no dts, ffprobe makes them
    up."""
    tracks: dict[int, list[Packet]] = {}
    for r in copy:
        tracks.setdefault(r.stream, []).append(r)
    pictures = [rows for rows in tracks.values() if rows[0].kind == "video"]
    sound = [tracks[s] for s in sorted(tracks) if tracks[s][0].kind == "audio"]
    if len(pictures) != 1 or len(pictures[0]) != original.counts.get(original.video):
        return "the copy has a different number of pictures than the original"
    if len(sound) != len(original.sound):
        return "the copy has a different number of sound tracks than the original"
    start = None            # how much later the whole copy starts (a file may not start before 0)
    rough = {k for first, _ in original.runs[original.video] for k in range(first, first + ROUGH)}
    for k, (a, b) in enumerate(zip(original.times[original.video], pictures[0])):
        if a is None or b.pts is None:
            continue
        start = b.pts - a if start is None else start
        if abs(b.pts - a - start) > (ROUGH_TOLERANCE if k in rough else PICTURE_TOLERANCE):
            return "a picture of the copy is at a wrong time"
    start = start or 0.0
    for s, got in zip(original.sound, sound):
        if cancelled is not None and cancelled():
            raise Cancelled
        planned = original.times[s]
        track = original.tracks.get(s)
        if track is not None and track.converted_to:
            if not _covers(got, [None if a is None else a + start for a in planned]):
                return "sound of the copy is missing or at a wrong time"
            continue
        if len(got) != len(planned):
            skipped = set(original.fragments(s))
            planned = [a for k, a in enumerate(planned) if k not in skipped]
        if len(got) != len(planned):
            return "a sound track of the copy has a different number of packets than the original"
        if any(a is not None and b.pts is not None and abs(b.pts - a - start) > SOUND_TOLERANCE
               for a, b in zip(planned, got)):
            return "sound of the copy is at a wrong time"
    return ""


def _covers(got: list[Packet], planned: list[float | None]) -> bool:
    """Whether a converted track has sound at every planned time, and none well before or after."""
    times = [t for t in planned if t is not None]
    have = sorted((r.pts, r.pts + r.duration) for r in got if r.pts is not None)
    if not times or not have:
        return not times and not have
    # (one packet after the other: sound of two parts in one place would overlap)
    at = have[0][0]
    for r in got:
        if r.pts is not None:
            if abs(min(r.pts - at, 0.0)) > LENGTH_TOLERANCE:
                return False
            at = max(at, r.pts) + r.duration
    starts = [a for a, _ in have]
    for t in times:
        k = bisect.bisect_right(starts, t + LENGTH_TOLERANCE) - 1
        if k < 0 or have[k][1] < t - LENGTH_TOLERANCE:
            return False
    return (have[0][0] > min(times) - LENGTH_TOLERANCE
            and have[-1][1] < max(times) + LENGTH_TOLERANCE + max(b - a for a, b in have) + 0.1)


def finish(original: Plan, partial: str, final: str, on_start=None, cancelled=None) -> tuple[str, str]:
    """Check the written copy against the original, and give it its real name if it is right.
    Returns (what is wrong, "") or ("", the name it got). It never replaces a file: if `final`
    appeared meanwhile, the copy gets the next free name. Runs in a worker thread (reads the whole
    copy again)."""
    try:
        problem = compare(original, listing(partial, on_start, cancelled), cancelled)
    except RuntimeError as e:
        return f"the copy could not be read back ({e})", ""
    if problem or (cancelled is not None and cancelled()):
        return problem, ""
    for attempt in range(5):
        name = unique_path(final)
        try:
            os.rename(partial, name)       # (Windows refuses a name that exists; others would replace it)
            return "", name
        except OSError as e:
            if attempt == 4:
                return f"the copy could not be given its name ({e})", ""
            time.sleep(0.15)               # a virus scanner may have the new file open
    return "", ""
