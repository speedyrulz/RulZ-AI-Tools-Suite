"""Shots: find the hard cuts, cut each shot to its own file and join the finished shots back into one video.
No model work. The joined video has exactly the frames, speed and sound of the original."""
import os

import numpy as np

from .. import media
from ..errors import UserError

MIN_SHOT = 17  # frames: shorter than this is not a shot (a flash, a glitch) and the model needs a few frames anyway
SMALL = (48, 27)
CUT, DARK_CUT = 14, 8  # how much the small pictures change at a cut, of 255; dark shots differ less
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


def is_cut(jumps, light, index):
    """jumps: how much every picture differs from the one before. light: how bright every picture is. A small jump is only a
    cut between dark pictures, and when it stands out clearly: a subtitle, or the end of a fade, is none."""
    jump, around = jumps[index], jumps[max(index - 6, 1):index] + jumps[index + 1:index + 7]
    if jump < CUT and (jump < DARK_CUT or jump < (light[index - 1] + light[index]) / 4 or jump < 2 * max(around, default=0)):
        return False
    return not around or (jump >= max(around) and jump > 2.5 * float(np.median(around)) + 4)


def find_cuts(clip, check=lambda: None):
    """(cuts, the clip as it really is). A cut is a picture that differs from the one before far more than its neighbours do:
    a hard cut. Slow fades are not found; the person adds those by hand."""
    jumps, light, before = [], [], None

    def see(small):
        nonlocal before
        small = small.astype(np.float32)
        jumps.append(0.0 if before is None else float(np.abs(small - before).mean()))
        light.append(float(small.mean()))
        before = small
        check()

    clip, shown = media.look(clip, see=see, size=SMALL)
    # searchsorted: the first frame that shows this picture
    cuts = [int(np.searchsorted(shown, index)) for index in range(1, len(jumps)) if is_cut(jumps, light, index)]
    return clean_cuts(cuts, clip.frames), clip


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
