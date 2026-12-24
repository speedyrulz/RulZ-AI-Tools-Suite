"""Start RulZ ComfyUI Launcher (double-click this file, or use Launch.cmd)."""
import os
import sys


def _report(text):
    """pythonw has no console: without a box, a start that fails here would show nothing at all."""
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, text, "RulZ ComfyUI Launcher", 0x10)   # the error icon
    elif sys.stderr is not None:
        print(text, file=sys.stderr)


def _load():
    """The app's main(), or None after saying why it cannot be loaded (usually: PySide6 is not installed)."""
    try:
        from rulz_comfy_launcher.app import main
    except ImportError as exc:
        # pythonw.exe has no output, so name the python.exe next to it: the packages must be in this Python.
        python = sys.executable or "python"
        if os.path.basename(python).lower() == "pythonw.exe":
            python = os.path.join(os.path.dirname(python), "python.exe")
        _report(f"The launcher could not be loaded: {exc}\n\nInstall what it needs, from the launcher's folder:\n\n"
                f"\"{python}\" -m pip install -r requirements.txt")
        return None
    return main


if __name__ == "__main__":
    start = _load()
    sys.exit(1 if start is None else start())
