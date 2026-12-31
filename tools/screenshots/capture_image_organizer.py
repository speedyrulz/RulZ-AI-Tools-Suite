"""Screenshots of RulZ Image Organizer: every picture of its README, catalog gallery and wiki pages.

One command, with a venv that has PySide6, OpenCV, numpy and Pillow (the Image Preparer venv has them), started on a
hidden desktop so that no window shows:

    set CUDA_VISIBLE_DEVICES=-1
    IO -B hidden_desktop.py -- IO -B capture_image_organizer.py --work R:\\io-demo --photos R:\\Photos --out R:\\final

* The app runs from apps/RulZ-Image-Organizer in this repository.
* The library is made here: drawn people (make_demo_people.py) and drawn landscapes (make_demo_images.py). Nobody
  in it exists. The app's own face finder scans them on the CPU.
* --photos is where the demo photos go (the Library and the viewer show this path); without it, below --work.
* The face recognizer cannot tell drawings apart, so who is who, the names, expressions and poses are written with
  the app's own Database methods after the scan, from the list make_demo_people.py made. The one face left for
  "Review suggestions" also gets a made-up embedding, or the drawing would score far above the grouping threshold.
* RULZ_DATA_DIR, APPDATA, LOCALAPPDATA, USERPROFILE and TEMP point below --work; the script stops if it opened a file
  under your real profile (Python's own files aside). Nothing goes over the network.
* --work is cleared on every run, and so are "Camera Roll" and "Wallpapers" in --photos (only folders this script
  made). --out gets the pictures under their repo paths.
"""
from __future__ import annotations

import argparse
import ctypes
import os
import shutil
import sys
import time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", "apps", "RulZ-Image-Organizer"))
sys.dont_write_bytecode = True
sys.path[:0] = [HERE, REPO]

ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True, help="demo library and app data (cleared on every run)")
ap.add_argument("--photos", help="folder for the demo photos (default: Photos below --work)")
ap.add_argument("--out", required=True, help="finished pictures, under their paths in the repo")
args = ap.parse_args()

from demo_guard import own_folder  # noqa: E402

work = Path(os.path.abspath(args.work))
out = Path(os.path.abspath(args.out))
own_folder(work)
photo_root = Path(os.path.abspath(args.photos or work / "Photos"))
own_folder(photo_root)
camera, walls = photo_root / "Camera Roll", photo_root / "Wallpapers"
for folder in (camera, walls, work / "data", work / "profile"):
    shutil.rmtree(folder, ignore_errors=True)
    if folder.exists():
        sys.exit(f"could not clear {folder}")

# ---- the app sees only folders below --work ----
real_profile = os.path.normcase(os.path.abspath(os.environ["USERPROFILE"]))
allowed = [os.path.normcase(os.path.abspath(p)) for p in (sys.prefix, sys.base_prefix, HERE, REPO, str(work), str(photo_root), str(out))]
strays: set[str] = set()


def _watch(event, a):
    if event == "open" and isinstance(a[0], str):
        path = os.path.normcase(os.path.abspath(a[0]))
        if path.startswith(real_profile + os.sep) and not any(path.startswith(x) for x in allowed):
            strays.add(path)


for var, sub in (("USERPROFILE", "profile"), ("APPDATA", "profile/Roaming"), ("LOCALAPPDATA", "profile/Local"),
                 ("TEMP", "profile/Temp"), ("TMP", "profile/Temp")):
    (work / sub).mkdir(parents=True, exist_ok=True)
    os.environ[var] = str(work / sub)
(work / "data").mkdir()
os.environ["RULZ_DATA_DIR"] = str(work / "data")
os.environ["RULZ_THEME"] = "dark"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.pop("RULZ_BACKGROUND", None)
sys.addaudithook(_watch)

# ---- the demo library ----
from make_demo_images import generate as landscapes  # noqa: E402
from make_demo_people import generate as people_pictures  # noqa: E402

manifest = people_pictures(str(camera), str(work / "people.json"))
landscapes(str(camera), 22, 7, False, True, "img", 1600, "2026-01", [2] * 11)
landscapes(str(walls), 11, 21, False, True, "titles", 1600, "2026-01", [1] * 11)


def system_dpi() -> int:
    u = ctypes.windll.user32
    u.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
    u.SetThreadDpiAwarenessContext.argtypes = [ctypes.c_void_p]
    old = u.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))  # per-monitor v2, this thread only
    try:
        return u.GetDpiForSystem()
    finally:
        u.SetThreadDpiAwarenessContext(old)


if system_dpi() != 96:
    os.environ["QT_SCALE_FACTOR"] = f"{96 / system_dpi():.6f}"

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from PySide6.QtCore import QEventLoop, Qt  # noqa: E402
from PySide6.QtGui import QIcon  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from rulz import clustering, config  # noqa: E402
from rulz.db import Database, to_blob  # noqa: E402
from rulz.faces import FaceAttrs  # noqa: E402
from rulz.ui import theme  # noqa: E402
import rulz.ui.main_window as mw  # noqa: E402


def check(ok, what: str) -> None:
    if not ok:
        sys.exit("stopped, no pictures to trust: " + what)


check(os.path.normcase(str(config.data_dir())) == os.path.normcase(str(work / "data")), str(config.data_dir()))
check(os.environ["APPDATA"].startswith(str(work)) and os.environ["LOCALAPPDATA"].startswith(str(work)),
      "APPDATA or LOCALAPPDATA is not below --work")

QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
app = QApplication(sys.argv[:1])
app.setApplicationName(config.APP_NAME)
app.setOrganizationName("RulZ")
app.setWindowIcon(QIcon(str(config.resource_path("assets", "icon.ico"))))
theme.apply(app, True)


def pump(seconds: float):
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents(QEventLoop.AllEvents, 50)
        time.sleep(0.01)


def wait(ready, what: str, limit: float = 60) -> None:
    end = time.time() + limit
    while not ready():
        check(time.time() < end, "timed out waiting for " + what)
        pump(0.2)


README = "apps/RulZ-Image-Organizer/docs/screenshots/"
CATALOG = "catalog/image-organizer/screenshots/"
WIKI = "wiki/images/image-organizer/"


def save(widget, *names, size):
    pump(0.3)
    if app.focusWidget():
        app.focusWidget().clearFocus()  # no focus ring on whatever was pressed last
    if widget is win:
        win.toast.hide()
        check(app.activeModalWidget() is None, "a dialog is open")
        pump(0.1)
    image = widget.grab().toImage()
    check(size is None or (image.width(), image.height()) == size, f"{names[0]} is {image.width()}x{image.height()}")
    raw = work / "grab.png"
    check(image.save(str(raw)), "could not save a grab")
    with Image.open(raw) as im:
        rgb = im.convert("RGB")
    for name in names:
        path = out / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if name.endswith(".jpg"):
            rgb.save(path, "JPEG", quality=90, optimize=True)
        else:
            rgb.save(path, "PNG", optimize=True)
        print("saved", name, rgb.size, flush=True)
    raw.unlink()


# ---- "Choose your look", with the Light card picked (it previews the light theme) ----
from rulz.ui.dialogs import ThemeChoiceDialog  # noqa: E402

win = None
look = ThemeChoiceDialog()
look.light_card.setChecked(True)
look.show()
pump(1.0)
save(look, README + "05-choose-your-look.png", WIKI + "choose-your-look.png", size=None)
look.reject()
look.deleteLater()
theme.apply(app, True)

# ---- scan ----
db = Database()
for folder in (camera, walls):
    check(not db.add_folder(str(folder)), f"could not add {folder}")
db.close()

win = mw.MainWindow()
try:
    win.resize(1600, 960)
    win.move(40, 20)
    win.show()
    pump(1.5)
    wait(lambda: not (win.scanner.running or win.scanner.queued), "the scan", 100)
    print("scan:", win.scanner.last_message, flush=True)
    win.scanner.stop()
    win.scanner.wait(8000)

    # ---- who is who (a second connection: nothing of this lands in Undo) ----
    db = Database()
    rows = db.q("SELECT f.id, f.x, f.y, f.w, f.h, f.yaw, f.pitch, f.roll, p.id AS photo, p.path FROM faces f "
                "JOIN photos p ON p.id=f.photo_id")
    by_file: dict[str, list] = {}
    for r in rows:
        by_file.setdefault(os.path.basename(r["path"]), []).append(r)
    found: dict[str, list] = {}  # name -> [(face row, photo file, manifest face)]
    used = set()
    for entry in manifest:
        for face in entry["faces"]:
            x, y, w, h = face["box"]
            near = [r for r in by_file.get(entry["file"], [])
                    if abs(r["x"] + r["w"] / 2 - x - w / 2) < w / 2 and abs(r["y"] + r["h"] / 2 - y - h / 2) < h / 2]
            check(near, f"no face found for {face['name']} in {entry['file']}")
            found.setdefault(face["name"], []).append((near[0], entry["file"], face))
            used.add(near[0]["id"])
    extra = [r["id"] for r in rows if r["id"] not in used]
    if extra:
        db.ignore_faces(extra)  # something in a landscape or a drawing that looked like a face
    db.unassign_faces([r["id"] for r in rows])

    def alone(name, pose=None):
        """The pictures with only this person, head and shoulders or in the given pose, in the order they were drawn."""
        single = {e["file"] for e in manifest if len(e["faces"]) == 1}
        return [(r, f, face) for r, f, face in found[name] if f in single and face["pose"] == pose]

    def frontal(name):
        straight = [t for t in alone(name) if abs(t[0]["yaw"]) < 0.1 and abs(t[0]["roll"]) < 4
                    and t[2]["expression"] == "happy"]
        check(straight, f"no straight portrait of {name}")
        return max(straight, key=lambda t: t[0]["w"] * t[0]["h"])

    # one face stays unsorted: it is the one "Review suggestions" offers
    loose = [t for t in alone("Marcus") if t[0]["id"] != frontal("Marcus")[0]["id"]][-1][0]["id"]
    named = ("Anna", "Marcus", "Priya", "Tom", "Lena", "David")
    ids = {}
    for name, faces in found.items():
        pid = db.create_person(name if name in named else None)
        ids[name] = pid
        db.assign_faces([r["id"] for r, _, _ in faces if r["id"] != loose], pid)
        db.set_cover(pid, frontal(name)[0]["id"])
        for r, _, face in faces:
            db.set_face_attrs(r["id"], FaceAttrs(face["expression"], 0.95, r["yaw"], r["pitch"], r["roll"]))
            db.set_face_pose(r["id"], face["pose"], False)
    # drawings look alike to the recognizer: without this, People asks "Same person?" about everyone
    everyone = sorted(ids.values())
    for i, a in enumerate(everyone):
        for b in everyone[i + 1:]:
            db.say_not_same(a, b)
    # The drawing left for "Review suggestions" is as like Marcus as the others (97%), and the app would have grouped it
    # by itself. It gets an embedding 0.36 from his faces' middle and at right angles to everything else about them.
    _, _, mine = db.embeddings(f"person_id=? AND {clustering._SURE}", (ids["Marcus"],))
    centre = mine.sum(0) / np.linalg.norm(mine.sum(0))
    basis = np.linalg.qr(np.vstack([centre, mine]).T)[0]
    other = np.random.default_rng(3).standard_normal(centre.size)
    other -= basis @ (basis.T @ other)
    other /= np.linalg.norm(other)
    made_up = 0.36 * centre + (1 - 0.36 ** 2) ** 0.5 * other
    db.x("UPDATE faces SET embedding=? WHERE id=?", (to_blob(made_up.astype(np.float32)), loose))
    offered = clustering.suggestions(db, ids["Marcus"])
    check([f for f, _ in offered] == [loose] and 0.33 <= offered[0][1] <= 0.38, f"suggestions: {offered}")
    print("suggestion score:", round(offered[0][1], 3), flush=True)
    db.close()

    win.data_changed()
    win.scanner.last_message = "Up to date."  # what a next start says; a rescan would regroup the drawings
    win.library.status.setText(win.scanner.last_message)

    def page(index, seconds=2.5):
        win.navigate(index)
        pump(seconds)

    def timeline_ids():
        page(win.PHOTOS, 2.0)
        return win.photos._photo_ids()

    def photo_id(file):
        return next(p.id for p in win.db.photos() if os.path.basename(p.path) == file)

    def viewer(photo_ids, index, *names, size):
        win.open_viewer(photo_ids, index)
        pump(2.5)
        save(win, *names, size=size)
        win.viewer.close_viewer()
        pump(0.5)

    # ---- README and catalog, 1600x960 ----
    big = (1600, 960)
    page(win.PHOTOS, 4.0)
    save(win, README + "01-photos-dark.png", CATALOG + "01-photos-timeline.png", size=big)
    win.set_theme(False)
    page(win.PHOTOS, 3.0)
    save(win, README + "02-photos-light.png", size=big)
    win.set_theme(True)

    photos = timeline_ids()
    pair = next(e["file"] for e in manifest if [f["name"] for f in e["faces"]] == ["Anna", "Marcus"])
    viewer(photos, photos.index(photo_id(pair)), README + "03-photo-viewer.png", CATALOG + "02-photo-viewer.png",
           size=big)

    page(win.PHOTOS, 1.0)
    win.photos.filter_btn.setChecked(True)
    pump(2.0)
    save(win, README + "04-search-filters.png", CATALOG + "03-search-filters.png", size=big)
    win.photos.filter_btn.setChecked(False)
    page(win.LIBRARY, 2.0)
    save(win, CATALOG + "04-library.png", size=big)

    # ---- wiki, 1360x860 ----
    small = (1360, 860)
    win.resize(*small)
    page(win.LIBRARY, 2.0)
    save(win, WIKI + "library-dark.jpg", size=small)
    page(win.PEOPLE, 4.0)
    save(win, WIKI + "people-dark.jpg", size=small)
    win.set_theme(False)
    page(win.PEOPLE, 3.0)
    save(win, WIKI + "people-light.jpg", size=small)
    win.set_theme(True)

    marcus = ids["Marcus"]
    page(win.PEOPLE, 1.0)
    detail = win.people.detail
    win.people.open_person(marcus, detail.TAB_SUGGEST)
    wait(lambda: detail._data(marcus).suggestion_tiles is not None, "the suggestions")
    pump(1.5)
    count = len(detail._data(marcus).suggestion_tiles)
    check(count == 1, f"expected exactly one suggestion, got {count}")
    detail._update_hint()
    save(win, WIKI + "person-suggestions.jpg", size=small)
    detail.tabs.set_current(detail.TAB_PHOTOS)
    detail._tab_changed(detail.TAB_PHOTOS)
    pump(2.5)
    save(win, WIKI + "person-photos.jpg", size=small)
    detail.tabs.set_current(detail.TAB_FACES)
    detail._tab_changed(detail.TAB_FACES)
    pump(2.0)
    detail.faces.selected = {detail.faces.flat[1].key}
    detail.faces.selectionChanged.emit()
    detail.faces.viewport().update()
    pump(1.0)
    save(win, WIKI + "person-faces.jpg", size=small)

    page(win.PHOTOS, 1.0)
    win.photos.filter_btn.setChecked(True)
    standing = next(b for group in win.photos.chips.values() for b in group if b.text() == "Standing")
    standing.click()
    pump(3.0)
    check(len(win.photos._photo_ids()) == 5, f"Standing finds {len(win.photos._photo_ids())} photos, not 5")
    save(win, WIKI + "search-filters.jpg", size=small)
    standing.click()
    win.photos.search.setText("Priya smiling")
    pump(3.0)
    check(2 <= len(win.photos._photo_ids()) <= 12, f"the search finds {len(win.photos._photo_ids())} photos")
    save(win, WIKI + "search-text.jpg", size=small)
    win.photos.search.clear()
    win.photos.filter_btn.setChecked(False)
    pump(1.0)

    viewer(photos, photos.index(photo_id(frontal("Anna")[1])), WIKI + "viewer-face.jpg", size=small)
    viewer(photos, photos.index(photo_id(alone("Marcus", "standing")[0][1])), WIKI + "viewer-pose.jpg", size=small)
finally:
    win.scanner.stop()
    win.scanner.wait(8000)
    win.close()
    pump(0.5)
    app.quit()

check(not strays, "files under your profile were opened: " + ", ".join(sorted(strays)))
print("done", flush=True)
