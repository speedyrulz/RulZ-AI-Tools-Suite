"""Screenshots of RulZ Simple Video Clip Extractor using the repo's own sample videos and a drawn facade video.

Run with a venv that has PySide6, av and numpy; Pillow is not needed:

    "C:\\simplest-video-edit\\.venv\\Scripts\\python.exe" -B capture_clip_extractor.py ^
        --videos R:\\Videos --config R:\\ce-config --out R:\\out\\clip-extractor ^
        --readme R:\\out-readme\\clip-extractor --cv2-path "<a Python 3.12 site-packages with OpenCV>"

* The app runs from apps/rulz-simple-video-clip-extractor in this repository. Its preferences live in
  QSettings("SimpleCut", "SimpleCut") = the registry; SIMPLECUT_SETTINGS_INI points them at an .ini in --config
  (use a fresh folder), so the registry is neither read nor written and default preferences are shown.
* The repo's samples (test_pattern_10s.mp4, skin_cast.mp4 + skin_reference.png, a drawn cartoon face) are copied
  to --videos, so the paths the dialogs show read R:\\... . facade.mp4 (a drawn building seen from below, leaning
  inwards) is made there too, for the Distortion repair window.
* The Distortion repair window needs OpenCV. If the venv has none, --cv2-path appends a site-packages folder
  that has it (same Python version) to sys.path; anything the venv has itself still wins.
* Qt renders at 100 %, so the images have the same pixel size whatever the display scaling is: on a monitor at
  100 % if there is one (title bars are then drawn at 100 % too), else with QT_SCALE_FACTOR = 96 / system DPI.
* Dialogs are modal (exec()), so a QTimer fires inside the dialog's event loop, moves it to the middle of the main
  window, captures it with PrintWindow (wincap.py), composites it over QWidget.grab() of the main window, then
  cancels it. Nothing is exported. The Export dialog's Output box and the colour match window's photo name
  show the made-up R:\\Videos folder.
* --videos, --out and --readme must be new, empty or made by this script before; so must --config, which is cleared.
  LOCALAPPDATA, APPDATA, USERPROFILE and TEMP point below --config. Nothing is played, so no sound comes out.
* --out gets the catalog set (01-05), --readme the app README's docs/screenshots set (main-dark, main-light,
  clip-list, scene-cuts, choose-your-look, colour-match, distortion-repair). scenes.mp4 (six
  scenes with hard cuts, from ffmpeg's test pictures and the samples) is made in --videos for scene-cuts.
"""
from __future__ import annotations

import argparse
import ctypes
import os
import shutil
import sys
import threading
import time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", "apps", "rulz-simple-video-clip-extractor"))

ap = argparse.ArgumentParser()
ap.add_argument("--videos", required=True, help="workspace folder for the sample videos")
ap.add_argument("--config", required=True)
ap.add_argument("--out", required=True, help="catalog set")
ap.add_argument("--readme", default="", help="README set (docs/screenshots); skipped if empty")
ap.add_argument("--cv2-path", default="", help="site-packages folder with OpenCV, if the venv has none")
ap.add_argument("--size", default="1612x940", help="main window size for the catalog set")
ap.add_argument("--readme-size", default="1612x900", help="main window size for the README set")
args = ap.parse_args()
sys.dont_write_bytecode = True
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)
from demo_guard import own_folder  # noqa: E402

args.videos, args.config, args.out = (os.path.abspath(d) for d in (args.videos, args.config, args.out))
args.readme = args.readme and os.path.abspath(args.readme)
for d in (args.videos, args.config, args.out, args.readme):
    if d:
        own_folder(Path(d))
for name in ("home", "clip-lists"):
    shutil.rmtree(os.path.join(args.config, name), ignore_errors=True)
if os.path.exists(os.path.join(args.config, "SimpleCut.ini")):
    os.remove(os.path.join(args.config, "SimpleCut.ini"))
for name in ("LOCALAPPDATA", "APPDATA", "USERPROFILE", "HOME", "TEMP", "TMP"):
    os.environ[name] = os.path.join(args.config, "home", name.lower())
    os.makedirs(os.environ[name], exist_ok=True)
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"


def give_up():
    print("error: the capture took too long, stopped", flush=True)
    os._exit(3)


watchdog = threading.Timer(600, give_up)  # a dialog that never closes must not leave this running
watchdog.daemon = True
watchdog.start()
if args.cv2_path:
    sys.path.append(args.cv2_path)

INI = os.path.join(args.config, "SimpleCut.ini")
os.environ["SIMPLECUT_SETTINGS_INI"] = INI


def system_dpi() -> int:
    u = ctypes.windll.user32
    u.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
    u.SetThreadDpiAwarenessContext.argtypes = [ctypes.c_void_p]
    old = u.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))  # per-monitor v2, this thread only
    try:
        return u.GetDpiForSystem()
    finally:
        u.SetThreadDpiAwarenessContext(old)


def plain_monitor() -> bool:
    """Is there a monitor at 100 % display scaling? Windows draws a window's title bar at its monitor's scaling,
    which QT_SCALE_FACTOR does not reach, so the windows go to that monitor when there is one."""
    from ctypes import wintypes

    u, shcore = ctypes.windll.user32, ctypes.windll.shcore
    proc = ctypes.WINFUNCTYPE(wintypes.BOOL, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
    found = []

    def cb(monitor, *_):
        x, y = ctypes.c_uint(), ctypes.c_uint()
        shcore.GetDpiForMonitor(ctypes.c_void_p(monitor), 0, ctypes.byref(x), ctypes.byref(y))
        found.append(x.value)
        return True

    u.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
    u.SetThreadDpiAwarenessContext.argtypes = [ctypes.c_void_p]
    old = u.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
    try:
        u.EnumDisplayMonitors(None, None, proc(cb), None)
    finally:
        u.SetThreadDpiAwarenessContext(old)
    return 96 in found


PLAIN = plain_monitor()
if not PLAIN and system_dpi() != 96:
    os.environ.setdefault("QT_SCALE_FACTOR", f"{96 / system_dpi():.6f}")

import numpy as np  # noqa: E402

# ---- the sample videos, copied so the dialogs show R:\ paths
for name in ("test_pattern_10s.mp4", "skin_cast.mp4", "skin_reference.png"):
    shutil.copyfile(os.path.join(REPO, "samples", name), os.path.join(args.videos, name))

# Speech-like sound for the waveform strip: syllables of a voiced buzz in phrases with pauses,
# and a clap now and then (the samples' own steady tone would draw as a flat band).
SPEECH = ("aevalsrc='0.7*between(mod(t,3.1),0.25,2.2)*pow(abs(sin(2*PI*2.6*t+0.6*sin(5*t))),1.5)"
          "*(0.6*sin(2*PI*150*t)+0.3*sin(2*PI*300*t)+0.25*(random(0)-0.5))"
          "+0.95*between(mod(t,4.3),2.6,2.62)*(random(1)-0.5)*exp(-120*(mod(t,4.3)-2.6))'"
          ":s=48000:d=20")


def with_speech(path: str):
    """Swap a video's sound for SPEECH (in place)."""
    import subprocess
    tmp = path + ".speech.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path, "-f", "lavfi", "-i", SPEECH, "-map", "0:v:0",
                    "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-shortest", tmp], check=True)
    os.replace(tmp, path)


with_speech(os.path.join(args.videos, "test_pattern_10s.mp4"))


def make_facade_video(path: str, w: int = 1280, h: int = 720, seconds: float = 4.0, fps: int = 30):
    """A drawn building facade seen from below: its sides lean inwards (keystone), sky around it."""
    import av

    ss = 2  # supersampling
    W, H = w * ss, h * ss
    # facade plane in metres (30 x 20), mapped to a trapezoid narrower at the top
    src = np.array([[0, 0], [30, 0], [30, 20], [0, 20]], float)
    dst = np.array([[0.13 * W, 0.30 * H], [0.87 * W, 0.30 * H], [1.02 * W, 1.16 * H], [-0.02 * W, 1.16 * H]])
    a = []
    for (x, y), (u, v) in zip(src, dst):
        a.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        a.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    hm = np.linalg.svd(np.array(a))[2][-1].reshape(3, 3)
    inv = np.linalg.inv(hm)
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
    den = inv[2, 0] * xs + inv[2, 1] * ys + inv[2, 2]
    X = (inv[0, 0] * xs + inv[0, 1] * ys + inv[0, 2]) / den
    Y = (inv[1, 0] * xs + inv[1, 1] * ys + inv[1, 2]) / den
    t = ys / H
    img = np.empty((H, W, 3))
    img[..., 0] = 128 + 60 * t
    img[..., 1] = 186 + 34 * t
    img[..., 2] = 232 + 10 * t
    on = (X >= 0) & (X <= 30) & (Y >= 0) & (Y <= 20)
    wall = np.array([176.0, 132, 112])
    img[on] = wall
    img[on & (Y < 0.9)] = [128, 92, 80]                                   # parapet
    pitch_x, pitch_y = 30 / 11, 3.4
    cx, cy = np.mod(X, pitch_x), np.mod(Y - 1.6, pitch_y)
    win = on & (Y > 1.6) & (cx > 0.55) & (cx < 2.17) & (cy < 2.0)
    frame = win & ((cx < 0.67) | (cx > 2.05) | (cy < 0.12) | (cy > 1.88) | (np.abs(cx - 1.36) < 0.05))
    img[win] = [44, 54, 66]
    img[frame] = [236, 236, 230]
    ledge = on & (Y > 1.6) & (cy > 2.0) & (cy < 2.18) & (cx > 0.45) & (cx < 2.27)
    img[ledge] = [206, 170, 152]
    img = img.reshape(h, ss, w, ss, 3).mean(axis=(1, 3))
    rng = np.random.default_rng(3)
    img += rng.normal(0, 1.6, img.shape)
    rgb = np.clip(img + 0.5, 0, 255).astype(np.uint8)
    with av.open(path, "w") as out:
        st = out.add_stream("libx264", rate=fps)
        st.width, st.height, st.pix_fmt = w, h, "yuv420p"
        st.options = {"crf": "16", "g": str(fps)}
        for _ in range(int(seconds * fps)):
            for p in st.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
                out.mux(p)
        for p in st.encode():
            out.mux(p)


FACADE = os.path.join(args.videos, "facade.mp4")
make_facade_video(FACADE)


def make_scenes_video(path: str):
    """Six scenes of 2.5 s with hard cuts between them: ffmpeg's test pictures and the drawn face."""
    import subprocess
    norm = "scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720,setsar=1,fps=30,format=yuv420p"
    srcs = [["-f", "lavfi", "-i", "testsrc2=s=1280x720:r=30"],
            ["-f", "lavfi", "-i", "mandelbrot=s=1280x720:r=30"],
            ["-stream_loop", "-1", "-i", os.path.join(args.videos, "skin_cast.mp4")],
            ["-f", "lavfi", "-i", "smptehdbars=s=1280x720:r=30"],
            ["-stream_loop", "-1", "-i", os.path.join(args.videos, "test_pattern_10s.mp4")],
            ["-f", "lavfi", "-i", "cellauto=s=1280x720:r=30:rule=110"]]
    cmd = ["ffmpeg", "-v", "error", "-y"]
    for s in srcs:
        cmd += s
    graph = ";".join(f"[{i}:v]{norm},trim=end_frame=75,setpts=PTS-STARTPTS[v{i}]" for i in range(len(srcs)))
    graph += ";" + "".join(f"[v{i}]" for i in range(len(srcs))) + f"concat=n={len(srcs)}:v=1:a=0[out]"
    subprocess.run(cmd + ["-filter_complex", graph, "-map", "[out]", "-c:v", "libx264", "-crf", "18",
                          "-preset", "veryfast", path], check=True)
    with_speech(path)


SCENES = os.path.join(args.videos, "scenes.mp4")
make_scenes_video(SCENES)

from PySide6.QtCore import QEventLoop, QPoint, QRectF, QTimer  # noqa: E402
from PySide6.QtGui import QColor, QPainter  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog  # noqa: E402

import simplecut.app as app_mod  # noqa: E402
import simplecut.defaults as defaults_mod  # noqa: E402
from simplecut import theme  # noqa: E402

assert os.path.normcase(os.path.normpath(defaults_mod.settings().fileName())) == os.path.normcase(INI)
assert not defaults_mod.stored_theme(), "use a fresh --config folder"
app = QApplication(sys.argv)
theme.apply(app)
import wincap  # noqa: E402

# the top left corner of the 100 % monitor (its scale is 1 then), else of the usual one
corner = next((sc for sc in app.screens() if PLAIN and sc.devicePixelRatio() == 1.0),
              app.primaryScreen()).geometry().topLeft()


def pump(seconds: float):
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents(QEventLoop.AllEvents, 50)
        time.sleep(0.01)


def save(img, folder, name):
    if not folder:
        return
    path = os.path.join(folder, name)
    img.save(path)
    print("saved", path, img.width(), "x", img.height(), flush=True)


def grab_frame(widget):
    """PrintWindow capture with the title bar drawn active (WM_NCACTIVATE; the focus isn't taken)."""
    hwnd = int(widget.winId())
    ctypes.windll.user32.SendMessageW(ctypes.c_void_p(hwnd), 0x0086, 1, 0)
    pump(0.3)
    w, h, bgra = wincap.capture(hwnd, "frame")
    return wincap.to_qimage(w, h, bgra)


def composite(main, dlg):
    origin = main.mapToGlobal(QPoint(0, 0))
    frame = dlg.frameGeometry()
    dlg.move(origin.x() + (main.width() - frame.width()) // 2, origin.y() + (main.height() - frame.height()) // 2)
    pump(0.5)
    base = main.grab().toImage()
    hwnd = int(dlg.winId())
    shot = grab_frame(dlg)
    w, h = shot.width(), shot.height()
    l, t, _, _ = wincap.frame_rect(hwnd)
    x, y = l - origin.x(), t - origin.y()
    if x < 0 or y < 0 or x + w > base.width() or y + h > base.height():
        raise RuntimeError(f"the dialog is not wholly inside the window: {x},{y} {w}x{h}")
    p = QPainter(base)
    p.fillRect(base.rect(), QColor(0, 0, 0, 90))
    for i in range(14, 0, -1):
        p.fillRect(x - i + 6, y - i + 10, w + 2 * i - 12, h + 2 * i - 12, QColor(0, 0, 0, 10))
    p.drawImage(x, y, shot)
    p.setPen(QColor(70, 70, 76))
    p.drawRect(x, y, w - 1, h - 1)
    p.end()
    return base


def modal_dialog():
    dlg = QApplication.activeModalWidget()
    if dlg is None:
        dlg = next((w for w in QApplication.topLevelWidgets() if isinstance(w, QDialog) and w.isVisible()), None)
    return dlg


def capture_modal(trigger, kind, shots, prep=None, delay_ms=1500, alone=False):
    """Run trigger() (which exec()s a dialog of class `kind`); capture it from inside its event loop.

    shots: [(folder, name)]. alone: save the dialog's own client area instead of a composite."""
    result = []

    def grab():
        dlg = modal_dialog()
        try:
            if type(dlg).__name__ != kind:
                raise RuntimeError(f"expected {kind}, got {type(dlg).__name__}")
            if prep:
                prep(dlg)
            pump(1.0)
            img = dlg.grab().toImage() if alone else composite(win, dlg)
            for folder, name in shots:
                save(img, folder, name)
            result.append(None)
        except BaseException as e:  # an exception in a timer is only printed, and the dialog would stay open
            result.append(e)
        finally:
            if dlg is not None:
                if hasattr(dlg, "close_without_saving"):
                    dlg.done(QDialog.Rejected)
                else:
                    dlg.reject()
    QTimer.singleShot(delay_ms, grab)
    trigger()
    pump(0.3)
    if result != [None]:
        sys.exit(f"error: no picture of {kind}: {result}")


def wait_for(done, what: str, limit: float = 30.0):
    t0 = time.time()
    while not done():
        if time.time() - t0 > limit:
            sys.exit(f"error: {what} was not ready in time")
        pump(0.2)


def open_video(path, wait=4.0):
    win.open_file(path)
    wait_for(lambda: win.info is not None and os.path.normcase(win.info.path) == os.path.normcase(path), path)
    wait_for(lambda: bool(win.info.keyframes), "the keyframe scan")  # lossless cuts wait for it
    wait_for(lambda: win._wave_thread is None, "the sound waveform")
    pump(wait)


def resize(size: str):
    w, h = (int(v) for v in size.split("x"))
    win.resize(w, h)
    pump(0.8)


# ---- "Choose your look": the first-run prompt, on its own
look = defaults_mod.ChooseLookDialog(app)
look.move(corner.x() + 200, corner.y() + 200)
look.show()
pump(1.2)
save(grab_frame(look), args.readme, "choose-your-look.png")
look.reject()   # = Dark
look.deleteLater()
pump(0.3)
defaults_mod.save_theme(theme.DARK)
# app.main() applies the chosen theme once more before it makes the window; without this the menu bar and the
# status bar keep Windows' own smaller font until the theme is switched
theme.apply_mode(app, theme.DARK)

win = app_mod.MainWindow()
win.move(corner.x() + 20, corner.y() + 20)
resize(args.size)
win.show()
pump(1.0)

# ---- a 16:9 crop and a 2.5 s fixed-length selection on the test pattern
TEST = os.path.join(args.videos, "test_pattern_10s.mp4")
open_video(TEST)
win.b_crop.setChecked(True)
win.aspect_combo.setCurrentText("16:9")
win.view.crop = QRectF(240, 100, 800, 450)
win.view.update()
win.view.cropChanged.emit()
win.len_sec.setValue(2.5)
win.seek_to(3.0)
pump(0.6)
win.b_fixed.setChecked(True)
pump(0.3)
win.seek_to(3.1)
pump(1.0)
save(win.grab().toImage(), args.out, "01-crop-and-fixed-length.png")
if args.readme:
    resize(args.readme_size)
    save(win.grab().toImage(), args.readme, "main-dark.png")
    win.set_theme(theme.LIGHT)
    pump(1.0)
    save(win.grab().toImage(), args.readme, "main-light.png")
    win.set_theme(theme.DARK)
    pump(0.8)
win.b_fixed.setChecked(False)
win.b_crop.setChecked(False)
win.aspect_combo.setCurrentText("Free")
pump(0.5)

# ---- the clip list: two clips already saved and a cropped one waiting (nothing is exported)
if args.readme:
    for a, b in ((1.0, 2.5), (4.0, 6.0)):
        win.seek_to(a)
        win.set_in()
        win.seek_to(b)
        win.set_out()
        win.add_to_list()
    for e in win.clips.entries:
        e.status, e.out_path = "done", os.path.join(args.videos, "test_pattern_10s_clip.mp4")
    win.b_crop.setChecked(True)
    win.aspect_combo.setCurrentText("9:16")
    win.seek_to(7.0)
    win.set_in()
    win.seek_to(9.0)
    win.set_out()
    win.add_to_list()
    win.seek_to(7.5)
    win.status.clearMessage()
    pump(1.0)
    save(win.grab().toImage(), args.readme, "clip-list.png")
    win._remove_clips(list(win.clips.entries))   # (the list is stored beside the .ini in --config)
    win.clear_marks()
    win.b_crop.setChecked(False)
    win.aspect_combo.setCurrentText("Free")
    pump(0.5)

# ---- scene cuts: found on a six-scene video, every scene added to the list, the third one marked
if args.readme:
    open_video(SCENES)
    win.find_scene_cuts()
    wait_for(lambda: win.scene_scores is not None, "the scene cuts", 60)
    win.add_scenes_to_list()
    for e in win.clips.entries[:2]:
        e.status, e.out_path = "done", os.path.join(args.videos, "scenes_clip.mp4")
    win._refresh_clips()
    win.seek_to(6.0)
    win.select_scene()
    win.seek_to(6.4)
    win.status.showMessage(win._scene_summary())
    pump(1.0)
    save(win.grab().toImage(), args.readme, "scene-cuts.png")
    win._remove_clips(list(win.clips.entries))
    win.clear_marks()
    pump(0.5)
    open_video(TEST)

# ---- In/Out on keyframes -> the Export dialog offers a lossless stream copy
win.seek_to(2.0)
pump(0.5)
win.set_in()
win.seek_to(6.0)
pump(0.5)
win.set_out()
win.seek_to(4.2)
pump(1.0)
def neutral_photo(dlg):
    """The colour match window names the reference photo with its folder: show the made-up one here too."""
    dlg.photo_label.setText("R:\\Videos\\" + os.path.basename(dlg.photo_label.text()))


def neutral_output(dlg):
    """The suggested name, in a made-up folder: the workspace's own says nothing to a reader."""
    dlg.out_path.setText("R:\\Videos\\" + os.path.basename(dlg.out_path.text()))
    dlg.out_path.setCursorPosition(0)


resize(args.size)
capture_modal(win.export_clip, "ExportDialog", [(args.out, "02-export-dialog.png")], prep=neutral_output)

# ---- Preferences
capture_modal(win.edit_preferences, "PreferencesDialog", [(args.out, "04-preferences.png")])

# ---- skin-tone colour match with the repo's synthetic sample (a drawn cartoon face, not a person)
defaults_mod.settings().setValue("ref_photo", os.path.join(args.videos, "skin_reference.png"))
open_video(os.path.join(args.videos, "skin_cast.mp4"))
win.seek_to(1.0)
pump(1.0)
capture_modal(win.match_color, "ColorMatchDialog", [(args.out, "03-colour-match.png")], prep=neutral_photo, delay_ms=2500)
if args.readme:
    resize(args.readme_size)
    capture_modal(win.match_color, "ColorMatchDialog", [(args.readme, "colour-match.png")], prep=neutral_photo, delay_ms=2500)


# ---- Distortion repair: Auto perspective (verticals) on the leaning facade; Auto crop is on by default
def straighten(dlg):
    dlg.resize(1612, 900)
    pump(1.5)
    dlg.c.perspective.auto_mode = "verticals"   # "Verticals only": a building seen from below
    dlg.run_auto_perspective()
    t0 = time.time()
    while dlg.busy or dlg.pending is not None or dlg.render_timer.isActive() or dlg.hq_timer.isActive():
        if time.time() - t0 > 30:
            raise RuntimeError("Distortion repair was not rendered in time")
        pump(0.1)
    pump(1.5)
    dlg.fit()
    pump(0.8)


if app_mod.REPAIR_UNAVAILABLE:
    sys.exit(f"error: {app_mod.REPAIR_UNAVAILABLE}")
else:
    import simplecut.repair.window as repair_window
    from PySide6.QtWidgets import QMessageBox

    class _NoBox(QMessageBox):  # an "Auto failed" box would block the capture: print it instead
        @staticmethod
        def information(_parent, title, text, *_a, **_k):
            print(f"[{title}] {text}", flush=True)

    repair_window.QMessageBox = _NoBox
    open_video(FACADE)
    win.seek_to(2.0)
    pump(1.0)
    capture_modal(win.open_repair, "AdjustmentsWindow",
                  [(args.out, "05-distortion-repair.png"), (args.readme, "distortion-repair.png")],
                  prep=straighten, delay_ms=2500, alone=True)

win.stop()
win.close()
pump(0.5)
app.quit()
