"""Entry point of the WebUI: `python webui.py [--host 127.0.0.1] [--port 7880] [--open]`."""
from __future__ import annotations

import argparse
import logging
import socket
import sys
from pathlib import Path

from . import APP_NAME, WEBUI_VERSION, settings, state

DEFAULT_PORT = 7880
PING_PATH = "/api/rulz-ping"


def register_pages() -> None:
    """Register the pages and routes with NiceGUI. Safe to call again after NiceGUI's globals were reset (the tests)."""
    from nicegui import app, ui
    from starlette.responses import RedirectResponse

    from . import compare_page, dataset_page, monitor_page, player, settings_page, train_page, wizard_page
    from .jobs import list_runs

    player.register_routes()
    compare_page.register_routes()

    @ui.page("/")
    def index():
        st = state.get()
        if st.jobs.is_running() or list_runs(st.output_root()):
            return RedirectResponse("/monitor")
        return RedirectResponse("/wizard")

    ui.page("/wizard")(wizard_page.build)
    ui.page("/dataset")(dataset_page.build)
    ui.page("/train")(train_page.build)
    ui.page("/monitor")(monitor_page.build)
    ui.page("/compare")(compare_page.build)
    ui.page("/settings")(settings_page.build)
    ui.page("/readme")(settings_page.build_readme)

    @app.get(PING_PATH)
    def ping() -> dict:
        return {"app": APP_NAME, "version": WEBUI_VERSION}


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
              "computer and read its audio folders.\n")
    ui.run(host=args.host, port=args.port, title=APP_NAME, favicon=favicon(), dark=theme.saved_dark(), reload=False,
           show=args.open, show_welcome_message=False, reconnect_timeout=10.0)


if __name__ == "__main__":
    main()
