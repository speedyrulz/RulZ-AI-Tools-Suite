"""Entry point: parses command line options and starts the NiceGUI server."""

from __future__ import annotations

import argparse
import functools
import json
import logging
import os
import shutil
import socket
import subprocess
import sys
import urllib.request
import webbrowser
from pathlib import Path

from . import APP_NAME, __version__
from .hostcheck import LocalHostOnly, extra_hosts_from_env, is_loopback_bind
from .service import Library

PING_PATH = '/api/rulz-ping'
DEFAULT_HOST = '127.0.0.1'
DEFAULT_PORT = 8785


@functools.cache
def _is_wsl() -> bool:
    if sys.platform.startswith('win'):
        return False
    if os.environ.get('WSL_DISTRO_NAME') or os.environ.get('WSL_INTEROP'):
        return True
    try:
        return 'microsoft' in Path('/proc/version').read_text(encoding='utf-8', errors='ignore').lower()
    except OSError:
        return False


def _platform_label() -> str:
    if sys.platform.startswith('win'):
        return 'Windows'
    if _is_wsl():
        return f"WSL ({os.environ.get('WSL_DISTRO_NAME', 'Linux')})"
    if sys.platform == 'darwin':
        return 'macOS'
    return 'Linux'


def _open_url(url: str) -> None:
    if _is_wsl():
        for cmd in (['wslview', url], ['explorer.exe', url], ['cmd.exe', '/c', 'start', '', url]):
            if shutil.which(cmd[0]):
                try:
                    subprocess.Popen(
                        cmd,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        cwd='/mnt/c' if Path('/mnt/c').exists() else None,
                    )
                    return
                except OSError:
                    continue
    webbrowser.open(url)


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


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog='rulz-model-library', description=APP_NAME)
    parser.add_argument('--host', default=None, help=f'Interface to listen on (default: {DEFAULT_HOST})')
    parser.add_argument('--port', type=int, default=None, help=f'Port (default: {DEFAULT_PORT})')
    parser.add_argument('--no-browser', action='store_true', help='Do not open a browser window on start')
    parser.add_argument('--version', action='version', version=f'{APP_NAME} {__version__}')
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(name)s: %(message)s')
    for noisy in ('httpx', 'httpx2', 'httpcore', 'httpcore2'):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    library = Library()
    if library.roots():
        # Bring the index up to date on every start (only new or changed files are read again). On a first start
        # with no folders yet, Library detects them and scans by itself.
        library.rescan()
    closed = {'done': False}

    def close_library() -> None:
        if not closed['done']:
            closed['done'] = True
            library.close()

    try:
        settings = library.settings()
        host = args.host or settings.host or DEFAULT_HOST
        port = args.port or settings.port or DEFAULT_PORT
        url = f'http://localhost:{port}'

        if not _port_free(host, port):
            if _already_running(port):
                print(f'{APP_NAME} is already running at {url} - opening it.')
                close_library()
                if not args.no_browser:
                    _open_url(url)
                return
            for candidate in range(port + 1, port + 30):
                if _port_free(host, candidate):
                    print(f'Port {port} is busy, using {candidate} instead.')
                    port, url = candidate, f'http://localhost:{candidate}'
                    break

        from nicegui import app, ui

        from .ui import register_pages, theme

        theme.setup()
        register_pages(library)

        if is_loopback_bind(host) and (extra := extra_hosts_from_env()) is not None:
            app.add_middleware(LocalHostOnly, extra=extra)

        @app.get(PING_PATH)
        def ping() -> dict:
            return {'app': APP_NAME, 'version': __version__}

        app.on_shutdown(close_library)

        print(f'\n  {APP_NAME} {__version__} on {_platform_label()}')
        print(f'  Open {url} in your browser  (Ctrl+C to stop)\n')
        if not is_loopback_bind(host):
            print('  WARNING: listening on the network. Anyone who can reach this port can view your model library.\n')

        show = not args.no_browser and not _is_wsl()
        if _is_wsl() and not args.no_browser:
            app.on_startup(lambda: _open_url(url))

        ui.run(
            host=host,
            port=port,
            title=APP_NAME,
            favicon=theme.FAVICON if theme.FAVICON.exists() else None,
            dark=bool(settings.dark),
            reload=False,
            show=show,
            show_welcome_message=False,
            reconnect_timeout=10.0,
        )
    finally:
        close_library()


if __name__ == '__main__':
    main()
