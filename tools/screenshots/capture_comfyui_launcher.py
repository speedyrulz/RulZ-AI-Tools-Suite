"""Screenshots of RulZ ComfyUI Launcher with made-up demo data, in the dark and the light theme.

Run through hidden_desktop.py with any Python that has PySide6 and Pillow (the app needs PySide6 only):

    python -B hidden_desktop.py -- python -B capture_comfyui_launcher.py --work R:\\comfy --out R:\\final

* The app runs from apps/RulZ-ComfyUI-Launcher in this repository.
* Nothing of the user's is touched. APPDATA, LOCALAPPDATA, USERPROFILE and TEMP point at folders below --work,
  and each theme gets its own config file there (demo configurations "Main", "Second" and "CPU test").
* Nothing starts a program or connects anywhere: the GPU monitor and the port watcher are stand-ins that report
  two made-up cards and no open port; the made-up ComfyUI folder C:\\ComfyUI is never looked at (the search for
  its Python is a stand-in too); wsl.exe, subprocess.Popen and socket.create_connection stop the script if the
  app asks for them. There is no tray icon. The Log page is fed with made-up text.
* Qt renders at 100 % (QT_SCALE_FACTOR = 96 / system DPI), so the images have the same pixel size whatever the
  display scaling is.
* The main window is grabbed with QWidget.grab(). --out is a folder laid out like the repository; the pictures
  go to catalog/comfyui-launcher/screenshots/ and apps/RulZ-ComfyUI-Launcher/docs/screenshots/ below it.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from demo_guard import own_folder

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", "apps", "RulZ-ComfyUI-Launcher"))

# Picture -> the files of the repository that hold it (the README and the gallery show the same picture).
CATALOG = "catalog/comfyui-launcher/screenshots/"
DOCS = "apps/RulZ-ComfyUI-Launcher/docs/screenshots/"
FILES = {
    ("dark", "settings"): (CATALOG + "01-settings.png", DOCS + "01-settings-dark.png"),
    ("dark", "log"): (CATALOG + "02-log.png", DOCS + "03-log.png"),
    ("light", "settings"): (CATALOG + "04-settings-light.png", DOCS + "02-settings-light.png"),
    ("light", "log"): (CATALOG + "05-log-light.png",),
}

ap = argparse.ArgumentParser()
ap.add_argument("--work", required=True, help="demo data folder (new, or one this script made)")
ap.add_argument("--out", required=True, help="folder laid out like the repository")
ap.add_argument("--size", default="1280x860", help="window size in pixels")
args = ap.parse_args()
WIDTH, HEIGHT = (int(v) for v in args.size.lower().split("x"))

WORK = Path(os.path.abspath(args.work))
own_folder(WORK)
for name in ("APPDATA", "LOCALAPPDATA", "USERPROFILE", "TEMP", "TMP"):
    folder = WORK / name.lower()
    folder.mkdir(exist_ok=True)
    os.environ[name] = str(folder)
os.environ["QT_QPA_PLATFORM"] = "windows"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.dont_write_bytecode = True
sys.path.insert(0, REPO)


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

from PIL import Image  # noqa: E402
from PySide6.QtCore import QEventLoop, QObject, QTimer, Signal  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel  # noqa: E402

from rulz_comfy_launcher import APP_NAME, __version__, winlaunch, wsl  # noqa: E402
from rulz_comfy_launcher.gpus import GpuInfo  # noqa: E402
from rulz_comfy_launcher.model import ConfigStore  # noqa: E402
from rulz_comfy_launcher.ui import main_window as mw  # noqa: E402
from rulz_comfy_launcher.ui import theme  # noqa: E402

# ---------------------------------------------------------------------------------------------------------
# made-up machine
# ---------------------------------------------------------------------------------------------------------
# Two cards: with a third one the status strip of a 1280 pixel wide window cuts off the temperatures.
GPUS = [
    GpuInfo(0, "GPU-5a1e0c3d-0000-4000-8000-000000000001", "NVIDIA GeForce RTX 5090", "00000000:01:00.0",
            3120, 32607, 4, 41),
    GpuInfo(1, "GPU-5a1e0c3d-0000-4000-8000-000000000002", "NVIDIA GeForce RTX 4090", "00000000:41:00.0",
            14860, 24564, 63, 58),
]
COMFY = "C:\\ComfyUI"
PYTHON = COMFY + "\\venv\\Scripts\\python.exe"


class FakeGpuMonitor(QObject):
    """Stands in for the nvidia-smi monitor: reports GPUS once and starts no process."""
    updated = Signal()

    def __init__(self, job=None, interval_seconds: int = 2, parent=None):
        super().__init__(parent)

    @property
    def available(self) -> bool:
        return True

    def gpus(self):
        return list(GPUS)

    def index_by_uuid(self):
        return {g.uuid: g.index for g in GPUS}

    def start(self):
        QTimer.singleShot(0, self.updated.emit)

    def stop(self):
        pass


class FakePortWatcher(QObject):
    """Stands in for the port probe: no port is ever open, nothing connects anywhere."""
    changed = Signal(int, bool)

    def __init__(self, interval_ms: int = 4000, parent=None):
        super().__init__(parent)

    def start(self):
        pass

    def stop(self):
        pass

    def set_interval(self, interval_ms):
        pass

    def set_ports(self, ports):
        pass

    def is_open(self, port):
        return False

    def forget(self, port):
        pass

    def check_now(self, *ports):
        pass


ASKED: list[str] = []   # what the app tried to start or reach; any entry fails the run


def tripwire(what: str):
    def stop(*_args, **_kwargs):
        ASKED.append(what)
        raise AssertionError(f"the app tried to use {what}")
    return stop


mw.GpuMonitor = FakeGpuMonitor
mw.PortWatcher = FakePortWatcher
mw.probe_port = lambda port, timeout=0.3: False
mw.MainWindow._build_tray = lambda self: None   # no icon in the user's notification area
wsl.Command = tripwire("wsl.Command")
wsl.run_bash = tripwire("wsl.run_bash")
wsl.list_distros = tripwire("wsl.exe -l")
subprocess.Popen = tripwire("subprocess.Popen")
socket.create_connection = tripwire("a network connection")
winlaunch.find_python = lambda comfy_dir, override="", *a, **k: winlaunch.PythonChoice(PYTHON, False, (PYTHON,))

# ---------------------------------------------------------------------------------------------------------
# made-up configurations and log
# ---------------------------------------------------------------------------------------------------------
COMMON = {"backend": "windows", "comfy_dir": COMFY, "python": "", "listen": "127.0.0.1"}
PROFILES = [
    dict(COMMON, id="demo-main", name="Main", port=8188, gpu_mode="select",
         gpus=[{"uuid": GPUS[0].uuid, "name": GPUS[0].name}],
         options={"--highvram": {"enabled": True, "value": ""},
                  "--preview-method": {"enabled": True, "value": "auto"}},
         env=[["HF_HOME", "C:\\ComfyUI\\models\\huggingface"]],
         auto_open=True, open_rulzflow=True, checked=True),
    dict(COMMON, id="demo-second", name="Second", port=8189, gpu_mode="select",
         gpus=[{"uuid": GPUS[1].uuid, "name": GPUS[1].name}],
         options={"--lowvram": {"enabled": True, "value": ""}}, checked=True),
    dict(COMMON, id="demo-cpu", name="CPU test", port=8190, gpu_mode="cpu", gpus=[]),
]

LOG_TEXT = """\
GPU 0 (PCI bus order): NVIDIA GeForce RTX 5090
Checkpoint files will always be loaded safely.
Total VRAM 32607 MB, total RAM 65301 MB
pytorch version: 2.9.1+cu130
Set vram state to: HIGH_VRAM
Device: cuda:0 NVIDIA GeForce RTX 5090 : cudaMallocAsync
Using pytorch attention
Python version: 3.12.10 (tags/v3.12.10:0cc8128, Apr  8 2025, 12:21:36) [MSC v.1943 64 bit (AMD64)]
ComfyUI version: 0.3.76
[Prompt Server] web root: C:\\ComfyUI\\web
Import times for custom nodes:
   0.0 seconds: C:\\ComfyUI\\custom_nodes\\websocket_image_save.py
   0.3 seconds: C:\\ComfyUI\\custom_nodes\\ComfyUI-Manager
   0.6 seconds: C:\\ComfyUI\\custom_nodes\\RulZFlow
Starting server

To see the GUI go to: http://127.0.0.1:8188
got prompt
model weight dtype torch.bfloat16, manual cast: None
Requested to load Flux
loaded completely 30210.2 11350.07 True
100%|##########| 20/20 [00:09<00:00,  2.14it/s]
Prompt executed in 14.62 seconds
"""


def write_config(mode: str) -> str:
    folder = WORK / "appdata" / APP_NAME / mode
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "config.json"
    data = {"version": 1,
            "settings": {"theme": mode, "last_profile": "demo-main", "close_to_tray": False},
            "profiles": PROFILES}
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


app = QApplication([sys.argv[0]])
app.setApplicationName(APP_NAME)
app.setApplicationVersion(__version__)


def pump(seconds: float) -> None:
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents(QEventLoop.AllEvents, 50)
        time.sleep(0.01)


def check(window, log_page: bool) -> None:
    """Stops instead of saving a picture that shows the wrong thing."""
    shown = [w.text() for w in window.findChildren(QLabel) if w.isVisible()]
    assert f"v{__version__}" in shown, "the version label is missing"
    assert window.folders.button.isVisible(), "there is no Open folder button"
    assert not window.editor.issues.isVisible(), window.editor.issues.text()
    if not log_page:
        assert window.editor.comfy_dir.text() == COMFY
        assert window.editor.python_found.text() == f"Found: {PYTHON}", window.editor.python_found.text()
    assert not ASKED, ASKED


def save(window, key) -> None:
    image = window.grab().toImage().convertToFormat(QImage.Format.Format_RGB888)
    picture = Image.frombuffer("RGB", (image.width(), image.height()), bytes(image.constBits()),
                               "raw", "RGB", image.bytesPerLine(), 1)
    for name in FILES[key]:
        path = Path(args.out) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        picture.save(path, optimize=True)
        print("saved", name, picture.width, "x", picture.height, flush=True)


def shoot(mode: str) -> None:
    store = ConfigStore(Path(write_config(mode)))
    store.load()
    assert str(store.path).startswith(str(WORK)), store.path  # never the user's own config
    assert store.settings.theme == mode and len(store.profiles) == 3, "the app did not read the demo config"
    theme.apply_theme(app, mode)
    window = mw.MainWindow(store)
    window.resize(WIDTH, HEIGHT)
    window.show()
    pump(1.0)

    window.tabs.setCurrentIndex(0)
    pump(0.5)
    check(window, False)
    save(window, (mode, "settings"))

    window._on_output("demo-main", LOG_TEXT)
    window._select_profile(store.find("demo-main"))
    window.tabs.setCurrentIndex(1)
    pump(0.8)
    check(window, True)
    save(window, (mode, "log"))

    window._closing_for_real = True
    window.close()
    window.deleteLater()
    pump(0.3)


for theme_mode in ("dark", "light"):
    shoot(theme_mode)
print("done", flush=True)
