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


def face(width=640, height=480, at=(320, 235), size=1.0):
    """A drawn face (BGR) that the face finder takes for one. Nobody's."""
    import cv2
    picture = np.full((height, width, 3), (150, 140, 120), np.uint8)
    x, y = at
    put = lambda dx, dy: (round(x + dx * size), round(y + dy * size))
    oval = lambda place, axes, colour, angle=0, start=0, end=360: cv2.ellipse(picture, put(*place), tuple(round(a * size) for a in axes), angle, start, end, colour, -1, cv2.LINE_AA)
    oval((0, -35), (128, 150), (40, 50, 70))  # hair
    cv2.rectangle(picture, put(-45, 110), put(45, 230), (120, 150, 195), -1)  # neck
    oval((0, 0), (105, 145), (140, 175, 220))
    for side in (-1, 1):
        oval((side * 42, -28), (25, 14), (120, 150, 195))
        oval((side * 42, -26), (19, 9), (240, 240, 240))
        oval((side * 42, -26), (9, 9), (60, 70, 90))
        oval((side * 42, -26), (4, 4), (15, 15, 15))
        oval((side * 42, -52), (27, 5), (40, 50, 70), -side * 4)
        oval((side * 11, 34), (6, 4), (80, 100, 150))
    oval((0, 26), (17, 13), (125, 160, 208))
    oval((0, 34), (15, 5), (110, 145, 195))
    oval((-4, 0), (6, 26), (150, 186, 230))
    oval((0, 74), (36, 11), (95, 95, 185))
    cv2.line(picture, put(-34, 73), put(34, 73), (60, 60, 120), max(round(2 * size), 1), cv2.LINE_AA)
    shade = cv2.GaussianBlur(picture, (0, 0), 1.5 * size).astype(np.float32)
    light = 1.06 - 0.22 * np.abs((np.arange(width) - x) / (110 * size)).clip(0, 1.4)[None, :, None] ** 2
    grain = np.random.default_rng(1).normal(0, 1.5, (height, width, 1))
    return (shade * light + grain).round().clip(0, 255).astype(np.uint8)
