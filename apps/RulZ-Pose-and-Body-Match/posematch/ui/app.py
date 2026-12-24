"""Start the app: read the command line and the settings, apply the theme, open the window."""

from __future__ import annotations

import argparse
import os
import sys
import threading
import traceback
from pathlib import Path

from PySide6.QtWidgets import QApplication, QMessageBox

from . import settings as settings_module
from . import theme
from .main_window import WINDOW_TITLE, MainWindow
from .startup import (  # noqa: F401 - the log's names are also used from here
    ERROR_LOG_MAX_BYTES,
    ERROR_LOG_NAME,
    _append_error_log,
    background_mode,
    error_log_path,
    log_failed_start,
)


def _folder_arg(text: str) -> Path:
    """A folder on the command line. Path("") is the current folder, so blank text is refused."""
    if not text.strip():
        raise argparse.ArgumentTypeError("the folder is empty")
    return Path(text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m posematch.ui", description="RulZ Pose and Body Match")
    parser.add_argument("--data-dir", type=_folder_arg, default=None, help="data folder (default: the app's folder under LOCALAPPDATA)")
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


def _show_failed_start(message: str) -> None:
    ensure_app()  # the failure can come before there is one
    QMessageBox.critical(None, WINDOW_TITLE, message)


def _report_failed_start(args: list[str], exc: Exception) -> None:
    """No window could be made: log it, print it and show it (pythonw has no console)."""
    try:
        data_dir = resolve_data_dir(build_parser().parse_args(args).data_dir)
    except Exception:  # noqa: BLE001 - this may be what failed
        data_dir = None
    message = log_failed_start(exc, data_dir)
    if sys.stderr is not None:
        traceback.print_exception(type(exc), exc, exc.__traceback__)
    if not background_mode():
        _show_failed_start(message)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        window = create_window(args)
    except Exception as exc:  # noqa: BLE001 - the error hooks are not there yet
        _report_failed_start(args, exc)
        return 1
    install_error_hooks(window.data_dir, window)
    for line in window.warnings:
        print(f"settings: {line}", file=sys.stderr)
    window.showMinimized() if background_mode() else window.show()
    show_startup_warnings(window)
    return QApplication.instance().exec()
