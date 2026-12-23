"""Start the app: read the command line and the settings, apply the theme, open the window."""

from __future__ import annotations

import argparse
import os
import sys
import threading
import traceback
from datetime import datetime, timezone
from pathlib import Path

from PySide6.QtWidgets import QApplication

from . import settings as settings_module
from . import theme
from .main_window import WINDOW_TITLE, MainWindow


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m posematch.ui", description="RulZ Pose and Body Match")
    parser.add_argument("--data-dir", type=Path, default=None, help="data folder (default: the app's folder under LOCALAPPDATA)")
    parser.add_argument("--engine", default=None, help="engine for this run, for example nlf-l (not saved)")
    parser.add_argument("--device", default=None, help="a card name or cpu, for this run (not saved)")
    parser.add_argument("--theme", choices=theme.MODES, default=None, help="theme for this run (not saved)")
    return parser


def resolve_data_dir(arg: Path | None) -> Path:
    if arg is not None:
        return Path(os.path.abspath(arg))  # file links need a full path
    from posematch.library.datadir import default_data_dir

    return default_data_dir()


def ensure_app(argv: list[str] | None = None) -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication(list(argv) if argv is not None else sys.argv[:1])
    app.setApplicationName(WINDOW_TITLE)
    return app


def create_window(argv: list[str] | None = None, runner_factory=None) -> MainWindow:
    """Parse the command line, load the settings, style the app and build the window (not shown).
    Command-line values apply to this run only; they are never written to settings.json."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.engine is not None:
        from posematch.engine.registry import engine_names

        if args.engine not in engine_names():
            parser.error(f"unknown engine {args.engine!r}; choose one of: {', '.join(engine_names())}")
    data_dir = resolve_data_dir(args.data_dir)
    settings, warnings = settings_module.load(data_dir)
    app = ensure_app()
    mode = args.theme or settings.theme
    theme.apply(app, mode)
    return MainWindow(
        data_dir, settings, engine=args.engine, device=args.device, mode=mode, warnings=warnings,
        runner_factory=runner_factory,
    )


def show_startup_warnings(window: MainWindow) -> None:
    """pythonw (start-windows.bat) has no stderr, so the startup warnings are also shown in the window."""
    if window.warnings:
        window.show_note("error", " ".join(window.warnings))


ERROR_LOG_NAME = "errors.log"
ERROR_LOG_MAX_BYTES = 1_000_000  # above this the log moves to errors.log.1 (one old copy is kept)


def error_log_path(data_dir: Path) -> Path:
    return Path(data_dir) / "logs" / ERROR_LOG_NAME


_error_log_lock = threading.Lock()  # two failing threads must not rotate or append at the same time


def _append_error_log(data_dir: Path, header: str, text: str) -> Path:
    path = error_log_path(data_dir)
    with _error_log_lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            if path.stat().st_size > ERROR_LOG_MAX_BYTES:
                os.replace(path, path.with_name(ERROR_LOG_NAME + ".1"))
        except FileNotFoundError:
            pass
        except OSError:
            pass  # the old log cannot be moved now: keep appending to it, the error is not lost
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(f"[{stamp}] {header}\n{text}\n")
    return path


def install_error_hooks(data_dir: Path, window=None) -> None:
    """Under pythonw (start-windows.bat) an unhandled error leaves no trace. Install
    ``sys.excepthook`` and ``threading.excepthook``: each appends the traceback to
    ``<data dir>/logs/errors.log``, calls the hook that was there, and, on the UI thread with a
    window, shows a short note that names the log. A hook never raises."""
    previous_sys = sys.excepthook
    previous_thread = threading.excepthook

    def record(header: str, exc_type, exc, tb) -> None:
        try:
            text = "".join(traceback.format_exception(exc_type, exc, tb))
            path = _append_error_log(data_dir, header, text)
        except Exception:  # noqa: BLE001 - a hook must never raise
            return
        if window is None or threading.current_thread() is not threading.main_thread():
            return
        try:
            window.show_note("error", f"Something went wrong. Details are in {path}")
        except Exception:  # noqa: BLE001 - e.g. the window is already deleted
            pass

    def sys_hook(exc_type, exc, tb) -> None:
        if not issubclass(exc_type, KeyboardInterrupt):
            record("Unhandled error", exc_type, exc, tb)
        try:
            previous_sys(exc_type, exc, tb)
        except Exception:  # noqa: BLE001
            pass

    def thread_hook(args) -> None:
        try:
            name = args.thread.name if args.thread is not None else "unknown"
            if not issubclass(args.exc_type, SystemExit):  # a thread ending quietly is not an error
                record(f"Unhandled error in thread {name}", args.exc_type, args.exc_value, args.exc_traceback)
        except Exception:  # noqa: BLE001
            pass
        try:
            previous_thread(args)
        except Exception:  # noqa: BLE001
            pass

    sys.excepthook = sys_hook
    threading.excepthook = thread_hook


def background_mode() -> bool:
    """RULZ_BACKGROUND=1 (also true/yes/on): an agent is testing the app, so its window opens minimized on
    the taskbar and nothing raises or activates it. Unset, or any other value: off."""
    return os.environ.get("RULZ_BACKGROUND", "").strip().lower() in ("1", "true", "yes", "on")


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    window = create_window(args)
    install_error_hooks(window.data_dir, window)
    for line in window.warnings:
        print(f"settings: {line}", file=sys.stderr)
    window.showMinimized() if background_mode() else window.show()
    show_startup_warnings(window)
    return QApplication.instance().exec()
