"""Shots: find the hard cuts, cut each shot to its own file and join the finished shots back into one video.
No model work. The joined video has exactly the frames, speed and sound of the original."""
import dataclasses
import os

import cv2
import numpy as np

from .. import media
from ..errors import UserError

MIN_SHOT = 17  # frames: shorter than this is not a shot (a flash, a glitch) and the model needs a few frames anyway
SMALL = (48, 27)
# LTX counts time in seconds and knows clips of 24 to 30 pictures per second. A shot of another speed is handed over as
# if it had one of these; every picture stays, and the finished video gets the original's speed back.
SLOWEST, FASTEST = 24.0, 30.0


def model_fps(fps):
    return fps if SLOWEST - 0.1 < fps < FASTEST + 0.1 else min(max(fps, SLOWEST), FASTEST)


def padded(frames):
    """The smallest length of the form 8k + 1, 17 or more, that holds the shot."""
    return max((max(int(frames), 1) + 6) // 8 * 8 + 1, MIN_SHOT)


def clean_cuts(cuts, total):
    """Sorted first frames of every shot, starting with 0, none closer than MIN_SHOT to the next or to the end."""
    kept = [0]
    for cut in sorted({int(cut) for cut in cuts}):
        if cut - kept[-1] >= MIN_SHOT and total - cut >= MIN_SHOT:
            kept.append(cut)
    return kept


def shots_of(cuts, total):
    """[(first frame, frame after the last)] for every shot."""
    return [(start, (cuts[index + 1] if index + 1 < len(cuts) else total)) for index, start in enumerate(cuts)]


def find_cuts(clip, check=lambda: None):
    """(cuts, number of frames really read). A cut is a frame that differs from the one before far more than its
    neighbours do: a hard cut. Slow fades are not found; the person adds those by hand."""
    jumps, before = [0.0], None

    def look(frame):
        nonlocal before
        small = cv2.resize(frame, SMALL, interpolation=cv2.INTER_AREA).astype(np.float32)
        if before is not None:
            jumps.append(float(np.abs(small - before).mean()))
        before = small

    cap = cv2.VideoCapture(clip.path)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            look(frame)
            check()
    finally:
        cap.release()
    if before is None:
        for frame in media.frames_of(clip):
            look(frame)
            check()
    total = len(jumps) if before is not None else 0
    if not total:
        raise UserError(f"Could not read {os.path.basename(clip.path)}. It may be damaged, or of a kind that cannot be read here.")
    cuts = []
    for index in range(1, total):
        jump = jumps[index]
        if jump < 14:
            continue
        around = jumps[max(index - 6, 1):index] + jumps[index + 1:index + 7]
        if not around or (jump >= max(around) and jump > 2.5 * float(np.median(around)) + 4):
            cuts.append(index)
    return clean_cuts(cuts, total), total


def cut_shots(clip, shots, files, pad=True, on_frame=lambda index: None):
    """Write the file of every shot that has none yet, in one read of the video, without sound. A shot is filled up with
    copies of its last frame to a length the model takes; `join` uses only the shot's own frames."""
    waiting = sorted((start, end, str(file)) for (start, end), file in zip(shots, files) if not os.path.isfile(file))
    if not waiting:
        return
    fps, last_needed = model_fps(clip.fps), waiting[-1][1]
    source, job, last = media.frames_of(clip), None, None

    def finish():
        nonlocal job
        start, end, writer = job
        job = None
        with writer:
            for _ in range((padded(end - start) if pad else max(end - start, MIN_SHOT)) - writer.count):
                writer.write(last)

    try:
        for index, frame in enumerate(source):
            if job is not None and index >= job[1]:
                finish()
            if index >= last_needed:
                break
            if job is None and waiting and index >= waiting[0][0]:
                start, end, file = waiting.pop(0)
                job = (start, end, media.Writer(file, clip.width, clip.height, fps, crf=4))
            if job is not None:
                last = frame
                job[2].write(frame)
            on_frame(index)
        if job is not None:
            finish()
    except BaseException:
        if job is not None:
            job[2].cancel()
        raise
    finally:
        source.close()
    if waiting:
        raise UserError("Could not cut the video into its shots: it has fewer pictures than expected. Look for the cuts again, then start again.")


def join(clip, parts, target, on_frame=lambda index: None):
    """parts: [(first frame, frame after the last, finished file or None for the original's own pictures)] in order
    -> one video without sound, at the size of the largest finished file."""
    made = [media.probe(file) for _, _, file in parts if file]
    big = max(made, key=lambda piece: piece.width * piece.height)
    done, own, own_index = 0, None, 0
    last_own = max((end for _, end, file in parts if not file), default=0)
    try:
        with media.Writer(target, big.width, big.height, clip.fps) as writer:
            for start, end, file in parts:
                if file:
                    read, last = media.frames_of(next(piece for piece in made if piece.path == str(file))), None
                    try:
                        for _ in range(start, end):
                            frame = next(read, None)
                            last = media.resize(frame, big.width, big.height) if frame is not None else last
                            if last is None:
                                raise UserError(f"Could not read {os.path.basename(str(file))}. Remove the kept parts on the Engine page, then start again.")
                            writer.write(last)  # a piece that came back short holds its last frame: the sound stays in place
                            done += 1
                            on_frame(done)
                    finally:
                        read.close()
                    continue
                own = own or media.frames_of(clip)
                frame = None
                while own_index < end and own_index < last_own:
                    fresh = next(own, None)
                    if fresh is None:
                        break
                    own_index += 1
                    if own_index > start:
                        frame = media.resize(fresh, big.width, big.height)
                        writer.write(frame)
                        done += 1
                        on_frame(done)
    finally:
        if own is not None:
            own.close()
    return str(target)


def part_of(clip, frames):
    """The same file, but only so many of its frames count."""
    return dataclasses.replace(clip, frames=frames)
