"""Made-up clips whose frames carry their number, so a lost or doubled frame is seen."""
import os
import subprocess

import numpy as np

from upscaler import media


def scene(number, index, width, height):
    """A picture with its own look per scene, something that moves, and its frame number readable as a row of black and
    white blocks along the top."""
    rng = np.random.default_rng(number)
    small = rng.integers(40, 215, (6, 10, 3), dtype=np.uint8)
    frame = media.resize(small, width, height).copy()
    x = 20 + index * 2 % (width - 60)
    frame[height // 2:height // 2 + 20, x:x + 20] = (30, 200, 240)
    block = width // 10
    for bit in range(10):
        frame[:16, bit * block:(bit + 1) * block] = 255 if index >> bit & 1 else 0
    return frame


def number_of(frame):
    """The frame number written by `scene`, at any size."""
    height, width = frame.shape[:2]
    block = width / 10
    row = frame[max(round(height * 4 / 180), 1)]
    return sum(1 << bit for bit in range(10) if row[int((bit + 0.5) * block)].mean() > 127)


def make_video(target, scenes, fps=24.0, width=320, height=180, sound=True):
    """scenes: the number of frames of each scene."""
    total, silent = sum(scenes), str(target) + ".silent.mp4"
    with media.Writer(silent, width, height, fps, crf=6, preset="veryfast") as writer:
        index = 0
        for number, frames in enumerate(scenes):
            for _ in range(frames):
                writer.write(scene(number, index, width, height))
                index += 1
    args = ["-i", silent]
    if sound:
        args += ["-f", "lavfi", "-t", f"{total / fps:.6f}", "-i", "sine=frequency=440:sample_rate=48000", "-c:a", "aac"]
    worked, said = media.run([*args, "-c:v", "copy", "-metadata", "title=secret folder", str(target)])
    assert worked, said
    os.remove(silent)
    return str(target)


def frames(path):
    return [frame.copy() for frame in media.frames_of(media.probe(path))]


BEEPS = (2, 5, 8)


def beeping(target, *how, seconds=10, fps=30, sound="aac"):
    """A clip with numbered pictures and a short beep at 2, 5 and 8 seconds. how: ffmpeg's arguments for making it from
    inputs 0 (pictures) and 1 (sound)."""
    silent = make_video(str(target) + ".pictures.mp4", (seconds * fps,), fps=fps, sound=False)
    beep = "+".join(f"between(t,{at},{at}.1)" for at in BEEPS)
    worked, said = media.run(["-i", silent, "-f", "lavfi", "-t", str(seconds), "-i", f"aevalsrc='0.8*sin(2*PI*880*t)*({beep})':s=48000",
                              *(how or ("-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", sound)), str(target)])
    assert worked, said
    return str(target)


def heard(file):
    """The number of the picture that is shown at every beep."""
    reader = media.start(["-nostdin", "-copyts", "-i", str(file), "-map", "0:a:0", "-af", "aresample=async=1:first_pts=0", "-ar", "8000", "-ac", "1",
                          "-f", "f32le", "-"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
    sound = np.abs(np.frombuffer(reader.communicate()[0], np.float32))
    media.ended(reader)
    loud = sound[:len(sound) // 40 * 40].reshape(-1, 40).max(1) > 0.1  # 5 ms each
    beeps = [index * 0.005 - media._describe(file)["start"] for index in np.flatnonzero(loud) if not loud[max(index - 40, 0):index].any()]
    clip, _ = media.look(media.probe(str(file)))
    shown = [number_of(frame) for frame in media.frames_of(clip)]
    return [shown[min(max(round((beep + 0.004 - clip.start) * clip.fps), 0), len(shown) - 1)] for beep in beeps]
