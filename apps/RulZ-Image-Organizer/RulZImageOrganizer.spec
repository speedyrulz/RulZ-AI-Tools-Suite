# PyInstaller spec – build with:  .\build.ps1
# -*- mode: python ; coding: utf-8 -*-

a = Analysis(
    ["run.py"],
    pathex=[],
    binaries=[],
    datas=[("models/*.onnx", "models"), ("assets/icon.ico", "assets"), ("assets/icon.png", "assets"),
           ("assets/logo_full_white.png", "assets"), ("assets/logo_full.png", "assets"),
           ("assets/places.tsv.gz", "assets")],
    hiddenimports=["pillow_heif",
                   # ui/player.py imports Qt Multimedia only when the first video is opened
                   "PySide6.QtMultimedia", "PySide6.QtNetwork",
                   # recycle.py (the Recycle Bin): without these "Remove duplicates" is off in the built app
                   "pythoncom", "pywintypes", "winerror", "win32api", "win32com", "win32com.shell",
                   "win32com.shell.shell", "win32com.shell.shellcon", "win32com.server", "win32com.server.policy",
                   "win32com.server.exception", "win32com.server.util"],
    excludes=[
        "tkinter", "matplotlib", "scipy", "pandas", "IPython", "pytest",
        "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick",
        "PySide6.Qt3DCore", "PySide6.QtQuick", "PySide6.QtQml",
        "PySide6.QtCharts", "PySide6.QtDataVisualization", "PySide6.QtPdf", "PySide6.QtBluetooth",
        "PySide6.QtSql", "PySide6.QtTest", "PySide6.QtDesigner",
    ],
    noarchive=False,
)
# Drop large DLLs this app never loads (software OpenGL, Qt Quick/QML/PDF, the Windows media backend and Qt
# Multimedia's Quick/Widgets parts). Videos need what is NOT in this list: OpenCV's FFmpeg (opencv_videoio_ffmpeg*:
# scanning, thumbnails and faces read videos with it), QtMultimedia with its FFmpeg plugin and DLLs (playing), and
# Qt6Network (Qt6Multimedia loads it). Dropping any of them leaves a build that lists videos but can't open them.
_UNUSED = ("opengl32sw", "qt6quick", "qt6qml", "qt6pdf", "qt6virtualkeyboard", "qt6opengl",
           "qt6multimediaquick", "qt6multimediawidgets", "windowsmediaplugin")
a.binaries = [b for b in a.binaries if not any(u in b[0].lower().replace("\\", "/").split("/")[-1] for u in _UNUSED)]

# What reading and playing a video needs. PyInstaller's hooks find most of it; this adds what they missed and stops
# the build when something is still absent, because a build without them only fails once someone opens a video.
def _ensure_video_files(binaries):
    import os

    import cv2
    import PySide6

    qt, cv = os.path.dirname(PySide6.__file__), os.path.dirname(cv2.__file__)

    def norm(entry):
        return entry[0].replace("\\", "/")

    have = [norm(b).lower().split("/")[-1] for b in binaries]
    # Qt's plugins go next to the platform plugin (platforms/qwindows.dll) in the build.
    root = next((norm(b).rsplit("platforms/", 1)[0] for b in binaries
                 if norm(b).lower().endswith("platforms/qwindows.dll")), "PySide6/plugins/")
    # (file name start, where it is, where it goes)
    needs = [("qt6multimedia.dll", qt, "PySide6/"), ("qt6network.dll", qt, "PySide6/"),
             ("avcodec-", qt, "PySide6/"), ("avformat-", qt, "PySide6/"), ("avutil-", qt, "PySide6/"),
             ("swresample-", qt, "PySide6/"), ("swscale-", qt, "PySide6/"),
             ("ffmpegmediaplugin.dll", os.path.join(qt, "plugins", "multimedia"), root + "multimedia/"),
             ("opencv_videoio_ffmpeg", cv, "cv2/")]
    out = list(binaries)
    for start, folder, dest in needs:
        if any(h.startswith(start) for h in have):
            continue
        found = sorted(f for f in (os.listdir(folder) if os.path.isdir(folder) else []) if f.lower().startswith(start))
        if not found:
            raise SystemExit(f"The build would not handle videos: {start}* is missing (looked in {folder}).")
        out.append((dest + found[0], os.path.join(folder, found[0]), "BINARY"))
    return out


a.binaries = _ensure_video_files(a.binaries)
a.datas = [d for d in a.datas if "/translations/" not in d[0].replace("\\", "/").lower()]
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="RulZ Image Organizer",
    icon="assets/icon.ico",
    console=False,
    upx=False,
    version=None,
)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="RulZ Image Organizer")
