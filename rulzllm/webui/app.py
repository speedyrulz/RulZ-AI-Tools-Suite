"""Entry point of the WebUI: `python webui.py [--host 127.0.0.1] [--port 7890] [--open]`."""
from __future__ import annotations

import argparse
import logging
import socket
import sys
from pathlib import Path

from . import APP_NAME, WEBUI_VERSION, settings, state

DEFAULT_PORT = 7890
PING_PATH = "/api/rulz-ping"


def rulz_status() -> dict:
    """What the tray supervisor (rulz_tray.py) asks before it quits the WebUI: {"busy", "what", "urls"}. Busy = a
    process this WebUI started that ending it would kill: a training run, a fit check, an export, a data check, a fit
    plan, a task-scores run. A job found again from its record after a restart is not a child of this process, so it
    is not counted. Cheap and never raises: whatever cannot be read counts as not busy."""
    what: list[str] = []
    try:
        st = state.get()
        for job, label in ((st.jobs, "A training run"), (st.fit, "A fit check"), (st.export, "An export"),
                           (st.prep, "A data check"), (st.plan, "A fit plan"), (st.taskscores, "A task-scores run")):
            proc = getattr(job, "_proc", None)
            if proc is not None and proc.poll() is None:
                what.append(label)
    except Exception:  # noqa: BLE001
        pass
    return {"busy": bool(what), "what": " and ".join(what), "urls": []}


def register_pages() -> None:
    """Register the pages and routes with NiceGUI. Safe to call again after NiceGUI's globals were reset (the tests)."""
    from nicegui import app, ui
    from starlette.responses import RedirectResponse

    from . import compare_page, data_page, export_page, monitor_page, settings_page, train_page
    from .jobs import list_runs

    if not hasattr(app.config, "reconnect_timeout"):
        app.config.reconnect_timeout = 3.0

    @ui.page("/")
    def index():
        st = state.get()
        if st.jobs.is_running() or list_runs(st.output_root()):
            return RedirectResponse("/monitor")
        return RedirectResponse("/data")

    ui.page("/data")(data_page.build)
    ui.page("/train")(train_page.build)
    ui.page("/monitor")(monitor_page.build)
    ui.page("/compare")(compare_page.build)
    ui.page("/export")(export_page.build)
    ui.page("/settings")(settings_page.build)

    @app.get(PING_PATH)
    def ping() -> dict:
        return {"app": APP_NAME, "version": WEBUI_VERSION}

    @app.get("/_rulz/status")
    def status() -> dict:
        return rulz_status()


def favicon() -> Path | None:
    icon = settings.package_root() / "assets" / "icon.png"
    return icon if icon.is_file() else None


def _port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if sys.platform != "win32":
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="webui.py", description=f"{APP_NAME} WebUI")
    parser.add_argument("--host", default="127.0.0.1", help="interface to listen on (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"port (default {DEFAULT_PORT})")
    parser.add_argument("--open", action="store_true", help="open the WebUI in the browser on start")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpcore", "watchfiles"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if not _port_free(args.host, args.port):
        print(f"Port {args.port} on {args.host} is busy. Pick another with --port.", file=sys.stderr)
        raise SystemExit(1)

    from nicegui import app, ui

    from . import theme
    from .hostcheck import LocalHostOnly, extra_hosts_from_env, is_loopback_bind

    st = state.get()
    st.host, st.port = args.host, args.port
    theme.setup()
    register_pages()
    # A server that listens on this computer only answers only this computer's own names (DNS rebinding).
    if is_loopback_bind(args.host) and (extra := extra_hosts_from_env()) is not None:
        app.add_middleware(LocalHostOnly, extra=extra)

    url = f"http://localhost:{args.port}"
    print(f"\n  {APP_NAME} WebUI {WEBUI_VERSION}\n  Open {url} in your browser  (Ctrl+C to stop)\n")
    if not is_loopback_bind(args.host):
        print("  WARNING: listening on the network. Anyone who can reach this port can start training runs on this "
              "computer and read its data folders.\n")
    ui.run(host=args.host, port=args.port, title=APP_NAME, favicon=favicon(), dark=theme.saved_dark(), reload=False,
           show=args.open, show_welcome_message=False, reconnect_timeout=10.0)


if __name__ == "__main__":
    main()
