# -*- mode: python ; coding: utf-8 -*-
# PyInstaller build file. Build with:  python -m PyInstaller --noconfirm "RulZ ComfyUI Launcher.spec"
# Two programs in one folder: the launcher (windowed) and rcl.exe (console, no Qt), sharing _internal.

EXCLUDES = ["torch", "numpy", "scipy", "matplotlib", "PIL", "tkinter", "pandas", "cv2",
            "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtQml",
            "PySide6.QtQuick", "PySide6.QtPdf", "PySide6.QtMultimedia"]

a = Analysis(
    ["main.pyw"],
    pathex=[],
    binaries=[],
    datas=[
        ("rulz_comfy_launcher/builtin_catalog.json", "rulz_comfy_launcher"),
        ("rulz_comfy_launcher/scripts/introspect_args.py", "rulz_comfy_launcher/scripts"),
        ("rulz_comfy_launcher/assets", "rulz_comfy_launcher/assets"),
    ],
    hiddenimports=[],
    hookspath=[],
    runtime_hooks=[],
    # Large packages that may be installed next to PySide6 but are never used here.
    excludes=EXCLUDES,
    noarchive=False,
)
pyz = PYZ(a.pure)

# rcl.exe: stdlib only (it must not pull in Qt).
r = Analysis(
    ["rcl_main.py"],
    pathex=[],
    binaries=[],
    datas=[],
    hiddenimports=[],
    hookspath=[],
    runtime_hooks=[],
    excludes=EXCLUDES + ["PySide6", "shiboken6"],
    noarchive=False,
)
rcl_pyz = PYZ(r.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="RulZ ComfyUI Launcher",
    debug=False,
    strip=False,
    upx=False,
    console=False,
    icon="rulz_comfy_launcher/assets/icon.ico",
)
rcl_exe = EXE(
    rcl_pyz,
    r.scripts,
    [],
    exclude_binaries=True,
    name="rcl",
    debug=False,
    strip=False,
    upx=False,
    console=True,
    icon="rulz_comfy_launcher/assets/icon.ico",
)
coll = COLLECT(
    exe,
    rcl_exe,
    a.binaries,
    a.datas,
    r.binaries,
    r.datas,
    strip=False,
    upx=False,
    name="RulZ ComfyUI Launcher",
)
