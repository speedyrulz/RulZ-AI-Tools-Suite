"""Entry point: parses command line options and starts the NiceGUI server."""

from __future__ import annotations

import argparse
import json
import logging
import socket
import sys
import urllib.request

from . import APP_NAME, __version__, config
from .hostcheck import LocalHostOnly, extra_hosts_from_env, is_loopback_bind
from .platform_utils import is_wsl, open_url, platform_label

PING_PATH = '/api/rulz-ping'


def _port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if sys.platform != 'win32':
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


def _already_running(port: int) -> bool:
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:{port}{PING_PATH}', timeout=1.5) as r:
            return json.loads(r.read().decode()).get('app') == APP_NAME
    except Exception:
        return False


def choose_port(port: int, port_free, already_running) -> tuple[str, int]:
    """Go through the configured port and the next 29 in order. A busy one that answers as this app -> ('open', port);
    the first free one -> ('start', port). Nothing free and nothing running: ('start', configured port), as before."""
    candidates = range(port, min(port + 30, 65536))  # 65535 is the highest port: binding 65536 raises OverflowError
    free: int | None = None
    for candidate in candidates:  # a running copy anywhere in the range wins over a free port
        if port_free(candidate):
            if free is None:
                free = candidate
        elif already_running(candidate):
            return 'open', candidate
    return 'start', port if free is None else free


def main(argv: list[str] | None = None) -> None:
    settings = config.get()
    parser = argparse.ArgumentParser(prog='rulz-hf-manager', description=APP_NAME)
    parser.add_argument('--host', default=None, help=f'Interface to listen on (default: {settings.host})')
    parser.add_argument('--port', type=int, default=None, help=f'Port (default: {settings.port})')
    parser.add_argument('--no-browser', action='store_true', help='Do not open a browser window on start')
    parser.add_argument('--version', action='version', version=f'{APP_NAME} {__version__}')
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(name)s: %(message)s')
    for noisy in ('httpx', 'httpx2', 'httpcore', 'httpcore2'):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    host = args.host or settings.host or '127.0.0.1'
    port = args.port or settings.port or 8765
    url = f'http://localhost:{port}'

    action, chosen = choose_port(port, lambda p: _port_free(host, p), _already_running)
    if action == 'open':
        url = f'http://localhost:{chosen}'
        print(f'{APP_NAME} is already running at {url} - opening it.')
        if not args.no_browser:
            open_url(url)
        return
    if chosen != port:
        print(f'Port {port} is busy, using {chosen} instead.')
        port, url = chosen, f'http://localhost:{chosen}'

    from nicegui import app, ui

    from .ui import browser, dashboard, settings_page, theme, vast_page  # noqa: F401  (registers the pages)

    theme.setup()

    # Only this computer's own names may reach a server that listens on this computer only (DNS rebinding:
    # see hostcheck.py). Listening on the network is the user's explicit choice and is left open.
    if is_loopback_bind(host) and (extra := extra_hosts_from_env()) is not None:
        app.add_middleware(LocalHostOnly, extra=extra)

    @app.get(PING_PATH)
    def ping() -> dict:
        return {'app': APP_NAME, 'version': __version__}

    print(f'\n  {APP_NAME} {__version__} on {platform_label()}')
    print(f'  Open {url} in your browser  (Ctrl+C to stop)\n')
    if not is_loopback_bind(host):
        print('  WARNING: listening on the network. Anyone who can reach this port can use your HF token.\n')

    # NiceGUI's own browser opening does not work from inside WSL; open the Windows browser ourselves.
    show = not args.no_browser and not is_wsl()
    if is_wsl() and not args.no_browser:
        app.on_startup(lambda: open_url(url))

    ui.run(
        host=host,
        port=port,
        title=APP_NAME,
        favicon=theme.FAVICON,
        dark=theme.saved_dark(),  # pages start in the saved look; theme.save_look() keeps this up to date
        reload=False,
        show=show,
        show_welcome_message=False,
        reconnect_timeout=10.0,
    )


if __name__ == '__main__':
    main()
