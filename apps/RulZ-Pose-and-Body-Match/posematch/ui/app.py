"""Start the app: read the command line and the settings, apply the theme, open the window."""

from __future__ import annotations

import argparse
import sys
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
        return arg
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


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    window = create_window(args)
    for line in window.warnings:
        print(f"settings: {line}", file=sys.stderr)
    window.show()
    show_startup_warnings(window)
    return QApplication.instance().exec()
