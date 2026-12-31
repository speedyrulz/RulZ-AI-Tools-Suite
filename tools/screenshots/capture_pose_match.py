"""Screenshots of RulZ Pose and Body Match with drawn figures and a stand-in pose engine.

Run through hidden_desktop.py with the app's own Python (PySide6, numpy, Pillow):

    python -B hidden_desktop.py -- <app venv>\\Scripts\\python.exe -B capture_pose_match.py --work R:\\pm --out R:\\final --library R:\\Pictures\\Poses

* The app runs from apps/RulZ-Pose-and-Body-Match in this repository, with its real windows and real scoring.
* No pose model runs. The window is told it uses the NLF engine, so it shows that engine's own label, but its
  runner is the app's InProcessRunner around a stand-in that answers with the joints each demo picture was drawn
  from. The default runner, subprocess.Popen and network connections stop the script if the app asks for them.
* The graphics card is made up (nvidia-smi is not started).
* The pictures in the demo libraries are drawn figures on plain backdrops. No photos.
* Nothing of the user's is touched: the data folder and APPDATA, LOCALAPPDATA, USERPROFILE and TEMP are folders
  below --work, and the --library folder if one is named (new, or one this script made). Nothing is copied to the clipboard and no folder is opened.
* The script runs itself twice: at 100 % for the whole windows and at 200 % for the close-ups of one panel.
* --out is a folder laid out like the repository; the pictures go to apps/RulZ-Pose-and-Body-Match/docs/images/
  and catalog/pose-match/screenshots/ below it.
* --library is the folder for the "Poses" library; the main window shows its path, so name one that may be seen.
  The whole windows are taken after the window was closed and opened again, so that no run times show.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import math
import os
import shutil
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

from demo_guard import own_folder

HERE = Path(__file__).resolve().parent
APP = HERE.parent.parent / "apps" / "RulZ-Pose-and-Body-Match"
DOCS = "apps/RulZ-Pose-and-Body-Match/docs/images/"
CATALOG = "catalog/pose-match/screenshots/"
CARD = "NVIDIA GeForce RTX 5090"
CARDS_CSV = f"0, {CARD}, GPU-5a1e0c3d-0000-4000-8000-000000000001, 31240, 32607\n"

ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True, help="demo data folder (new, or one this script made)")
ap.add_argument("--out", required=True, help="folder laid out like the repository")
ap.add_argument("--library", help="folder for the Poses library (default: below --work); its path shows")
ap.add_argument("--scale", type=int, choices=(1, 2), help="used by the script itself")
args = ap.parse_args()
# Not Path.resolve(): it would turn a mapped drive letter back into the folder behind it, user name included.
WORK = Path(os.path.abspath(args.work))
OUT = Path(os.path.abspath(args.out))
LIBRARY = Path(os.path.abspath(args.library)) if args.library else None

own_folder(WORK)  # also for a run of one scale only: it clears a folder below this one
if args.scale is None:
    for scale in (1, 2):
        code = subprocess.run([sys.executable, "-B", __file__, "--work", str(WORK), "--out", str(OUT),
                               "--scale", str(scale),
                               *(["--library", str(LIBRARY)] if LIBRARY else [])], timeout=300).returncode
        if code:
            sys.exit(code)
    sys.exit(0)

RUN = WORK / f"run{args.scale}"
PHOTOS = RUN / "Photos"
if RUN.exists():
    shutil.rmtree(RUN)  # inside --work, which own_folder has marked as demo data
RUN.mkdir(parents=True)
for name in ("APPDATA", "LOCALAPPDATA", "USERPROFILE", "TEMP", "TMP"):
    folder = RUN / name.lower()
    folder.mkdir()
    os.environ[name] = str(folder)
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["QT_QPA_PLATFORM"] = "windows"
sys.dont_write_bytecode = True
sys.path.insert(0, str(APP))


def system_dpi() -> int:
    u = ctypes.windll.user32
    u.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
    u.SetThreadDpiAwarenessContext.argtypes = [ctypes.c_void_p]
    old = u.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))  # per-monitor v2, this thread only
    try:
        return u.GetDpiForSystem()
    finally:
        u.SetThreadDpiAwarenessContext(old)


os.environ["QT_SCALE_FACTOR"] = f"{args.scale * 96 / system_dpi():.6f}"

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from PySide6.QtCore import QItemSelectionModel, QRect, Qt  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtWidgets import QAbstractButton, QApplication, QLabel  # noqa: E402

from posematch import gpu  # noqa: E402
from posematch.contract import (  # noqa: E402
    JOINT_INDEX, NUM_JOINTS, Person, facing_camera_person, person_from_joints3d, validate_person,
)
from posematch.engine.registry import create_engine  # noqa: E402
from posematch.engine.runner import InProcessRunner  # noqa: E402
from posematch.ui import engine_host, theme  # noqa: E402
from posematch.ui.main_window import MainWindow  # noqa: E402
from posematch.ui.settings import Settings  # noqa: E402

ASKED: list[str] = []


def tripwire(what: str):
    def stop(*_args, **_kwargs):
        ASKED.append(what)
        raise AssertionError(f"the app tried to use {what}")
    return stop


gpu._nvidia_smi_csv = lambda: CARDS_CSV
engine_host.default_runner_factory = tripwire("the real engine")
subprocess.Popen = tripwire("subprocess.Popen")
socket.create_connection = tripwire("a network connection")

# ---------------------------------------------------------------------------------------------------------
# poses: joints that differ from the app's standing person (x: image right, y: down, z: away)
# ---------------------------------------------------------------------------------------------------------
POSES: dict[str, dict[str, tuple[float, float, float]]] = {
    "standing": {},
    # the other arm raised: a mirrored match for "wave"
    "wave_other": {"right_elbow": (-0.42, -0.53, 0.0), "right_wrist": (-0.40, -0.83, -0.02)},
    "wave": {"left_elbow": (0.42, -0.53, 0.0), "left_wrist": (0.40, -0.83, -0.02)},
    "cheer": {"left_elbow": (0.37, -0.73, 0.0), "left_wrist": (0.46, -1.00, 0.0),
              "right_elbow": (-0.37, -0.73, 0.0), "right_wrist": (-0.46, -1.00, 0.0)},
    "arms_out": {"left_elbow": (0.48, -0.50, 0.0), "left_wrist": (0.76, -0.50, 0.0),
                 "right_elbow": (-0.48, -0.50, 0.0), "right_wrist": (-0.76, -0.50, 0.0)},
    "hands_on_hips": {"left_elbow": (0.45, -0.25, 0.03), "left_wrist": (0.15, -0.06, 0.0),
                      "right_elbow": (-0.45, -0.25, 0.03), "right_wrist": (-0.15, -0.06, 0.0)},
    "walking": {"left_knee": (0.11, 0.43, -0.22), "left_ankle": (0.11, 0.83, -0.40),
                "right_knee": (-0.11, 0.44, 0.17), "right_ankle": (-0.11, 0.79, 0.43),
                "left_elbow": (0.25, -0.21, 0.10), "left_wrist": (0.26, 0.01, 0.22),
                "right_elbow": (-0.25, -0.21, -0.10), "right_wrist": (-0.26, 0.00, -0.24)},
    "wide_stance": {"left_knee": (0.26, 0.43, 0.0), "left_ankle": (0.42, 0.83, 0.0),
                    "right_knee": (-0.26, 0.43, 0.0), "right_ankle": (-0.42, 0.83, 0.0)},
    "side_kick": {"left_knee": (0.47, 0.27, 0.0), "left_ankle": (0.86, 0.30, 0.0),
                  "right_elbow": (-0.45, -0.42, 0.0), "right_wrist": (-0.68, -0.33, 0.0)},
    "hand_to_head": {"right_elbow": (-0.46, -0.68, 0.0), "right_wrist": (-0.14, -0.80, -0.02)},
    "reaching": {"left_elbow": (0.23, -0.47, -0.29), "left_wrist": (0.22, -0.48, -0.58),
                 "right_elbow": (-0.23, -0.47, -0.29), "right_wrist": (-0.22, -0.48, -0.58)},
}


def joints_of(pose: str, yaw: float, jitter: float = 0.0, seed: int = 0) -> np.ndarray:
    joints = facing_camera_person().joints3d.astype(np.float64)
    for name, xyz in POSES[pose].items():
        joints[JOINT_INDEX[name]] = xyz
    if jitter:
        limbs = [i for n, i in JOINT_INDEX.items() if n.endswith(("elbow", "wrist", "knee", "ankle"))]
        joints[limbs] += np.random.default_rng(seed).normal(0.0, jitter, (len(limbs), 3))
    theta = -math.radians(yaw)
    c, s = math.cos(theta), math.sin(theta)
    x, z = joints[:, 0].copy(), joints[:, 2].copy()
    joints[:, 0] = x * c + z * s
    joints[:, 2] = -x * s + z * c
    return joints


def make_person(pose: str, yaw: float, width: int, height: int, cx: float = 0.5, size: float = 1.0,
                jitter: float = 0.0, seed: int = 0, score: float = 0.9) -> Person:
    joints = joints_of(pose, yaw, jitter, seed)
    conf = np.ones(NUM_JOINTS, dtype=np.float32)
    base = person_from_joints3d(joints.astype(np.float32), conf)
    flat = base.joints2d.astype(np.float64)
    # The same scale for every picture: a standing person is about two thirds of the picture's height.
    stand = person_from_joints3d(facing_camera_person().joints3d, conf).joints2d
    px = 0.60 * height * size / float(stand[:, 1].max() - stand[:, 1].min())
    j2 = np.empty_like(flat)
    hips = flat[[JOINT_INDEX["left_hip"], JOINT_INDEX["right_hip"]]].mean(axis=0)
    j2[:, 0] = (flat[:, 0] - hips[0]) * px + cx * width
    lowest = flat[:, 1].max()
    j2[:, 1] = (flat[:, 1] - lowest) * px + 0.91 * height
    pad = 0.035 * height * size
    lo, hi = j2.min(axis=0) - pad, j2.max(axis=0) + pad
    box = (float(max(lo[0], 0)), float(max(lo[1], 0)), float(min(hi[0], width)), float(min(hi[1], height)))
    person = Person(joints3d=base.joints3d, conf=base.conf, joints2d=j2.astype(np.float32), bbox=box,
                    det_score=score)
    validate_person(person)
    return person


# ---------------------------------------------------------------------------------------------------------
# drawing: solid figures made from the same joints
# ---------------------------------------------------------------------------------------------------------
WALLS = ((232, 224, 210), (208, 222, 212), (206, 220, 234), (222, 214, 232), (236, 226, 196), (214, 216, 220))
CLOTHES = ((34, 116, 128), (52, 92, 168), (74, 124, 74), (112, 82, 150), (176, 124, 36), (70, 80, 96))
SKIN = (201, 148, 112)
TROUSERS = (44, 52, 78)
HAIR = (62, 44, 34)
SHOES = (30, 30, 34)


def draw_figure(draw: ImageDraw.ImageDraw, person: Person, shirt, k: int, size: float) -> None:
    pts = {n: (float(person.joints2d[i][0]) * k, float(person.joints2d[i][1]) * k) for n, i in JOINT_INDEX.items()}
    depth = {n: float(person.joints3d[i][2]) for n, i in JOINT_INDEX.items()}
    stand_height = 0.60 * size * draw.im.size[1]
    w = stand_height / 100.0

    def capsule(a, b, width, colour):
        draw.line([a, b], fill=colour, width=int(width))
        for x, y in (a, b):
            r = width / 2
            draw.ellipse([x - r, y - r, x + r, y + r], fill=colour)

    def mid(a, b):
        return ((pts[a][0] + pts[b][0]) / 2, (pts[a][1] + pts[b][1]) / 2)

    parts = []  # (depth, function), drawn far to near
    for side in ("left", "right"):
        shoulder, elbow, wrist = (f"{side}_{n}" for n in ("shoulder", "elbow", "wrist"))
        hip, knee, ankle = (f"{side}_{n}" for n in ("hip", "knee", "ankle"))

        def arm(s=shoulder, e=elbow, h=wrist):
            capsule(pts[s], pts[e], 6.6 * w, shirt)
            capsule(pts[e], pts[h], 5.0 * w, SKIN)
            x, y = pts[h]
            draw.ellipse([x - 3.2 * w, y - 3.2 * w, x + 3.2 * w, y + 3.2 * w], fill=SKIN)

        def leg(h=hip, n=knee, a=ankle):
            capsule(pts[h], pts[n], 9.0 * w, TROUSERS)
            capsule(pts[n], pts[a], 7.0 * w, TROUSERS)
            x, y = pts[a]
            draw.ellipse([x - 5.0 * w, y - 2.2 * w, x + 5.0 * w, y + 4.2 * w], fill=SHOES)

        parts.append(((depth[elbow] + depth[wrist]) / 2, arm))
        parts.append(((depth[knee] + depth[ankle]) / 2 + 0.05, leg))

    def torso():
        shape = [pts["left_shoulder"], pts["right_shoulder"], pts["right_hip"], pts["left_hip"]]
        draw.polygon(shape, fill=shirt)
        for a, b in zip(shape, shape[1:] + shape[:1]):
            capsule(a, b, 8.5 * w, shirt)
        capsule(pts["left_shoulder"], mid("left_hip", "right_hip"), 7.0 * w, shirt)
        capsule(pts["right_shoulder"], mid("left_hip", "right_hip"), 7.0 * w, shirt)
        capsule(pts["left_hip"], pts["right_hip"], 9.5 * w, TROUSERS)
        neck = mid("left_shoulder", "right_shoulder")
        ears = mid("left_ear", "right_ear")
        capsule(neck, ears, 4.6 * w, SKIN)

    parts.append((0.0, torso))
    parts.sort(key=lambda item: -item[0])
    for _, part in parts:
        part()

    ex, ey = mid("left_ear", "right_ear")
    r = 7.4 * w
    nose_z = depth["nose"] - (depth["left_ear"] + depth["right_ear"]) / 2
    draw.ellipse([ex - r, ey - r, ex + r, ey + r], fill=HAIR)
    if nose_z < 0.045:  # the face is turned to the camera or sideways: show it, under a cap of hair
        fx = ex + (pts["nose"][0] - ex) * 0.45
        draw.ellipse([fx - r * 0.82, ey - r * 0.55, fx + r * 0.82, ey + r * 0.98], fill=SKIN)
        for eye in ("left_eye", "right_eye"):
            if depth[eye] < depth["left_ear"] / 2 + depth["right_ear"] / 2 + 0.02:
                x = pts[eye][0]
                draw.ellipse([x - 0.9 * w, ey - 0.2 * w, x + 0.9 * w, ey + 1.6 * w], fill=SHOES)


class Spec:
    def __init__(self, pose, yaw, cx=0.5, size=1.0, jitter=0.0, seed=0):
        self.pose, self.yaw, self.cx, self.size, self.jitter, self.seed = pose, yaw, cx, size, jitter, seed


KNOWN: dict[str, list[Person]] = {}   # digest of a picture's pixels -> the people drawn in it


def digest(rgb: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(rgb).tobytes()).hexdigest()


def picture(path: Path, *specs: Spec, look: int = 0, size=(384, 576)) -> Path:
    width, height = size
    k = 3  # drawn three times as large, then reduced: smooth edges
    wall = WALLS[look % len(WALLS)]
    image = Image.new("RGB", (width * k, height * k), wall)
    draw = ImageDraw.Draw(image)
    floor = tuple(int(c * 0.82) for c in wall)
    draw.rectangle([0, int(height * 0.84) * k, width * k, height * k], fill=floor)
    people = []
    for number, spec in enumerate(specs):
        person = make_person(spec.pose, spec.yaw, width, height, spec.cx, spec.size, spec.jitter, spec.seed,
                             score=0.95 - number * 0.05)
        people.append(person)
        draw_figure(draw, person, CLOTHES[(look + number * 2 + 1) % len(CLOTHES)], k, spec.size)
    image = image.resize((width, height), Image.Resampling.LANCZOS)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG")
    KNOWN[digest(np.asarray(Image.open(path).convert("RGB")))] = people
    return path


class StandInEngine:
    """Answers with the people a demo picture was drawn from. Takes the NLF engine's id, so that the library
    and the labels are those of that engine; no model is loaded."""

    def __init__(self) -> None:
        real = create_engine("nlf-l")  # loads nothing
        self.engine_id, self.has_joint_conf = real.engine_id, real.has_joint_conf

    def load(self, device: str) -> None:
        pass

    def analyse(self, image_rgb, boxes=None):
        if boxes is not None:
            raise RuntimeError("the stand-in engine has no answer for given boxes")
        return list(KNOWN[digest(image_rgb)])

    def unload(self) -> None:
        pass


# ---------------------------------------------------------------------------------------------------------
# demo libraries
# ---------------------------------------------------------------------------------------------------------
POSE_LIBRARY = [
    ("wave", 15), ("wave", 45), ("wave", -10), ("wave", -35), ("cheer", 0), ("cheer", 60), ("arms_out", 10),
    ("arms_out", -50), ("hands_on_hips", 30), ("hands_on_hips", -25), ("walking", 75), ("walking", -80),
    ("wide_stance", 0), ("wide_stance", 40), ("side_kick", 20), ("side_kick", -30), ("hand_to_head", 15),
    ("hand_to_head", -45), ("reaching", 80), ("reaching", -65), ("standing", 0), ("standing", 35),
    ("standing", 175), ("wave", 165), ("wave_other", -30), ("wave_other", 5),
]


def pose_library() -> Path:
    folder = LIBRARY or PHOTOS / "Poses"
    if LIBRARY:
        own_folder(folder)  # stops if it holds anything that no capture script made
        for old in folder.glob("*.png"):
            old.unlink()
    count: dict[str, int] = {}
    for number, (pose, yaw) in enumerate(POSE_LIBRARY):
        count[pose] = count.get(pose, 0) + 1
        picture(folder / f"{pose}_{count[pose]:02d}.png", Spec(pose, yaw, jitter=0.012, seed=number), look=number)
    empty = Image.new("RGB", (384, 576), WALLS[5])
    ImageDraw.Draw(empty).rectangle([0, 484, 384, 576], fill=(175, 177, 180))
    empty.save(folder / "empty_studio.png")
    KNOWN[digest(np.asarray(empty))] = []
    return folder


def shoot_library() -> Path:
    """Bursts of nearly the same pose, as from one photo shoot."""
    folder = PHOTOS / "Shoot"
    bursts = [("wave", 18, 6), ("hands_on_hips", -20, 5), ("walking", 70, 1), ("cheer", 10, 4), ("standing", 0, 1),
              ("arms_out", 30, 3), ("side_kick", -15, 1), ("hand_to_head", 40, 2), ("wave", -40, 1),
              ("wide_stance", 5, 1), ("reaching", 75, 1), ("standing", 90, 1)]
    number = 0
    for burst, (pose, yaw, count) in enumerate(bursts):
        for shot in range(count):
            number += 1
            picture(folder / f"shoot_{number:03d}.png",
                    Spec(pose, yaw + shot % 3 - 1, jitter=0.006, seed=1000 + number), look=burst)
    return folder


def group_library() -> Path:
    folder = PHOTOS / "Street"
    wide = (576, 384)
    picture(folder / "group_square.png", Spec("standing", 0, cx=0.30), Spec("wave", 20, cx=0.70, size=0.9),
            look=0, size=wide)
    picture(folder / "group_park.png", Spec("cheer", 0, cx=0.50), Spec("standing", -20, cx=0.18, size=0.85),
            Spec("wave", 30, cx=0.82, size=0.85), look=2, size=wide)
    picture(folder / "group_steps.png", Spec("arms_out", 0, cx=0.55), Spec("wave", 50, cx=0.17, size=0.82),
            Spec("standing", 10, cx=0.87, size=0.8), look=4, size=wide)
    for name, pose, yaw, look in (("wave_front", "wave", 0, 1), ("wave_side", "wave", 80, 3),
                                  ("walking", "walking", 40, 5), ("back_view", "standing", 170, 0),
                                  ("hips", "hands_on_hips", -60, 2)):
        picture(folder / f"{name}.png", Spec(pose, yaw), look=look)
    return folder


# ---------------------------------------------------------------------------------------------------------
# driving the window
# ---------------------------------------------------------------------------------------------------------
app = QApplication([sys.argv[0]])
app.setApplicationName("RulZ Pose and Body Match")


def pump(predicate, what: str, timeout: float = 40.0) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        app.processEvents()
        if predicate():
            return
        time.sleep(0.01)
    raise SystemExit(f"timed out waiting for {what}")


def settle(seconds: float = 1.0) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)


def make_window(data: str) -> MainWindow:
    theme.apply(app, "dark")
    settings = Settings(engine="nlf-l", device=CARD)
    window = MainWindow(RUN / data, settings, mode="dark",
                        runner_factory=lambda name, dev, idle: InProcessRunner(StandInEngine(), dev))
    # Not on the screen: Windows would keep a window that is shown no larger than the screen, which at 200 % is
    # too small for the pictures. It is laid out and grabbed the same way.
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    window.resize(1280, 800)
    window.show()
    settle(0.3)
    assert (window.width(), window.height()) == (1280, 800), window.size()
    return window


def add_library(window: MainWindow, folder: Path) -> None:
    panel = window.library_panel
    panel.open_new_dialog()
    dialog = panel.dialog
    dialog.name_edit.setText(folder.name)
    assert dialog.add_path(folder), "the library folder was refused"
    dialog.create_button.click()
    pump(lambda: panel.current_library() == folder.name, "the new library")
    panel.analyse_button.click()
    pump(lambda: not panel._running and panel.summary.isVisible(), "the analysis")
    listed = [panel.sources.item(i).text() for i in range(panel.sources.count())]
    assert len(listed) == 1 and listed[0].startswith(f"Folder: {folder} "), listed   # the drive letter, not the folder behind it


def search(window: MainWindow, image: Path) -> None:
    window.input_panel.use_path(str(image))
    pump(lambda: window._input_path == str(image) and not window._searching
         and window.results.model.rowCount() > 0, "the matches")
    settle(1.5)


def entry(window: MainWindow, stem: str):
    return next(e for e in window.results.model.entries() if Path(e.path).stem == stem)


def no_run_times(window: MainWindow, folder: Path) -> None:
    """The window as it opens on an analysed library: no run summary, and the library folder's own path."""
    texts = [w.text() for w in window.findChildren(QLabel) if not w.isHidden()]
    assert window.library_panel.summary.isHidden(), window.library_panel.summary.text()
    assert not [t for t in texts if any(s in t for s in ("Analysed now", "Took ", "to load"))], texts
    sources = window.library_panel.sources
    listed = [sources.item(i).text() for i in range(sources.count())]
    assert listed == [f"Folder: {folder} (with subfolders)"], listed


def check() -> None:
    assert not ASKED, ASKED


def write(image: QImage, *names: str, size: tuple[int, int] | None = None) -> None:
    image = image.convertToFormat(QImage.Format.Format_RGB888)
    out = Image.frombuffer("RGB", (image.width(), image.height()), bytes(image.constBits()), "raw", "RGB",
                           image.bytesPerLine(), 1)
    assert size is None or out.size == size, f"{names[0]} came out {out.size}, not {size}"
    for name in names:
        path = OUT / name
        path.parent.mkdir(parents=True, exist_ok=True)
        out.save(path, optimize=True)
        print("saved", name, out.width, "x", out.height, flush=True)


def shows(window: MainWindow, text: str) -> bool:
    return any(b.text() == text and b.isVisible() for b in window.findChildren(QAbstractButton))


def card_shot(window: MainWindow, first, last, width: int, height: int, name: str) -> None:
    """The panels from `first` down to `last` with the window's background around them; the window is made as
    tall as it takes for the picture to be width x height (in logical pixels)."""
    for _ in range(4):
        top = first.mapTo(window, first.rect().topLeft()).y()
        bottom = last.mapTo(window, last.rect().bottomRight()).y() + 1
        margin = (width - last.width()) // 2
        off = height - 2 * margin - (bottom - top)
        if not off:
            break
        window.resize(window.width(), window.height() + off)
        settle(0.5)
    assert margin >= 0 and off == 0, (margin, off, window.size())
    left = last.mapTo(window, last.rect().topLeft()).x()
    area = QRect(left - margin, top - margin, width, height)
    write(window.grab(area).toImage(), name, size=(width * 2, height * 2))


# ---------------------------------------------------------------------------------------------------------
# 100 %: main window, compare view, settings, new look
# ---------------------------------------------------------------------------------------------------------
def whole_windows() -> None:
    poses = pose_library()
    query = picture(PHOTOS / "Input" / "reference.png", Spec("wave", 25), look=3)

    window = make_window("data")
    add_library(window, poses)
    window.close()
    settle(1.0)
    window = make_window("data")  # opened again: the library is analysed already, no run summary with times
    pump(lambda: window.library_panel.current_library() == poses.name, "the saved library")
    search(window, query)
    no_run_times(window, poses)
    assert window.try_new_button.isVisible() and window.input_panel.batch_button.isVisible()
    assert shows(window, "Search options"), "there is no Search options button"
    check()
    write(window.grab().toImage(), DOCS + "main-window.png", CATALOG + "01-main-window.png", size=(1280, 800))

    mirrored = next(e for e in window.results.model.entries() if e.mirrored)
    assert Path(mirrored.path).stem.startswith("wave_other") and mirrored.total > 90, mirrored
    window.open_compare(mirrored)
    window.compare.resize(1100, 720)
    settle(1.5)
    check()
    write(window.compare.grab().toImage(), DOCS + "compare-view.png", CATALOG + "02-compare-view.png",
          size=(1100, 720))
    window.compare.close()

    window.open_settings()
    dialog = window.settings_dialog
    pump(lambda: not dialog._cards_pending and dialog.card_combo.count() > 0, "the card list")
    dialog.resize(dialog.width(), dialog.layout().totalHeightForWidth(dialog.width()))
    settle(1.0)
    assert CARD in dialog.card_combo.currentText(), dialog.card_combo.currentText()
    assert dialog.new_files_switch.isVisible() and not dialog.card_note.isVisible()
    check()
    write(dialog.grab().toImage(), DOCS + "settings.png", CATALOG + "03-settings.png")
    dialog.reject()
    settle(0.3)

    window.switch_look(True, save=False)
    window.resize(1280, 800)
    settle(2.0)
    check()
    no_run_times(window, poses)
    write(window.grab().toImage(), DOCS + "new-look.png", size=(1280, 800))
    window.close()


# ---------------------------------------------------------------------------------------------------------
# 200 %: search options, grouping, pins and marks, batch
# ---------------------------------------------------------------------------------------------------------
def close_ups() -> None:
    poses = pose_library()
    shoot = shoot_library()
    street = group_library()
    wave = picture(PHOTOS / "Input" / "reference.png", Spec("wave", 25), look=3)

    # Search options, with "Check everyone in a photo" on.
    window = make_window("street")
    add_library(window, street)
    search(window, wave)
    options = window.controls.search
    options.set_expanded(True)
    options.everyone_switch.setChecked(True)
    pump(lambda: any(e.path.endswith("group_square.png") and e.total > 90 for e in window.results.model.entries()),
         "everyone in the photos")
    settle(1.5)
    assert options.isVisible() and options.group_switch.isVisible(), "the opened options are not shown"
    check()
    card_shot(window, window.controls, window.results, 860, 810, DOCS + "search-options.png")
    window.close()

    # Similar poses grouped.
    window = make_window("shoot")
    add_library(window, shoot)
    search(window, wave)
    window.controls.search.set_expanded(True)
    window.controls.search.group_switch.setChecked(True)
    pump(lambda: "tiles for" in window.results.summary_text(), "the groups")
    window.controls.search.set_expanded(False)
    settle(1.5)
    check()
    card_shot(window, window.results, window.results, 856, 519, DOCS + "similar-poses.png")
    window.close()

    # Pinned and used results, two selected.
    window = make_window("marks")
    add_library(window, poses)
    search(window, wave)
    order = list(window.results.model.entries())
    store = window.shortlist.store
    for mark, keys in (("pinned", [order[0].key, order[2].key]), ("used", [order[1].key, order[2].key]),
                       ("hidden", [order[-1].key])):
        window.shortlist.set_mark(keys, mark, True)
        pump(lambda: not store.busy, "the marks")
        settle(0.5)
    model, grid = window.results.model, window.results.grid
    rows = [e.key for e in model.entries()]
    selection = grid.selectionModel()
    selection.clearSelection()
    for key in (order[0].key, order[1].key):
        selection.select(model.index(rows.index(key), 0), QItemSelectionModel.SelectionFlag.Select)
    selection.setCurrentIndex(model.index(rows.index(order[0].key), 0), QItemSelectionModel.SelectionFlag.NoUpdate)
    grid.scrollToTop()
    settle(1.5)
    assert "hidden" in window.results.summary_text(), window.results.summary_text()
    check()
    card_shot(window, window.results, window.results, 856, 563, DOCS + "shortlist.png")
    window.close()

    # A finished batch with one match left out, in a window of its own (no pins or marks).
    window = make_window("batch")
    add_library(window, poses)
    batch_folder = PHOTOS / "Batch"
    inputs = [
        picture(batch_folder / "portrait_street.png", Spec("wave", 30), look=1),
        picture(batch_folder / "two_dancers.png", Spec("cheer", 5, cx=0.36), Spec("arms_out", -10, cx=0.76, size=0.7),
                look=4),
        picture(batch_folder / "kick.png", Spec("side_kick", 12), look=2),
    ]
    none = batch_folder / "empty_hall.png"
    hall = Image.new("RGB", (384, 576), WALLS[0])
    ImageDraw.Draw(hall).rectangle([0, 484, 384, 576], fill=(190, 183, 172))
    hall.save(none)
    KNOWN[digest(np.asarray(hall))] = []
    window.open_batch([str(p) for p in inputs + [none]])
    batch = window.batch_window
    assert batch is not None
    batch.resize(1000, 700)
    settle(0.5)
    batch.top_n_spin.setValue(3)
    batch.start_button.click()
    pump(lambda: not batch.running and batch.picked_label.text() == "9 of 9 picked", "the batch")
    batch.list.toggle(0, 2)
    pump(lambda: batch.picked_label.text() == "8 of 9 picked", "the left out match")
    settle(2.0)
    check()
    write(batch.grab().toImage(), DOCS + "batch-window.png", size=(2000, 1400))
    batch.list.batch.items.clear()  # nothing to ask about on the way out
    window._quit_confirmed = True
    window.close()


code = 1
try:
    whole_windows() if args.scale == 1 else close_ups()
    print(f"done at {args.scale * 100} %", flush=True)
    code = 0
except BaseException:
    traceback.print_exc()
finally:
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)  # not a normal exit: windows and worker threads of a half done run may still be alive
