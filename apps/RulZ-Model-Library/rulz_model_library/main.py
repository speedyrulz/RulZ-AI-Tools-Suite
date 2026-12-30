"""Entry point: parses command line options and starts the NiceGUI server."""

from __future__ import annotations

import argparse
import errno
import functools
import json
import logging
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

try:  # the route of POST /_rulz/quit reads its annotation from here
    from starlette.requests import Request
except ImportError:  # (NiceGUI, and with it Starlette, is not installed: the start says so)
    Request = None  # type: ignore[assignment,misc]

from . import APP_NAME, __version__, config, instance
from .hostcheck import LocalHostOnly, extra_hosts_from_env, is_loopback_bind
from .service import Library

log = logging.getLogger(__name__)

PING_PATH = '/api/rulz-ping'
DEFAULT_HOST = '127.0.0.1'
DEFAULT_PORT = 8785
PORT_SPAN = 30  # the port in the settings and the next 29
MAX_PORT = 65535
RUNNING_WAIT = 10.0  # how long a second copy looks for the first one, which may still be starting
RESCAN_DELAY = 2.0  # seconds after the server is up that the rescan of every start begins
RESCAN_RETRY = 5.0  # it is tried again this many seconds later while a file action or another scan runs
ROUND_TIME = 2.0  # one round of that search: the settings port, then as many others as fit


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


def _bind_error(host: str, port: int) -> Exception | None:
    """Why this app cannot listen on host:port, or None when it can."""
    family = socket.AF_INET6 if ':' in host else socket.AF_INET
    try:
        with socket.socket(family, socket.SOCK_STREAM) as s:
            if sys.platform != 'win32':
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if family == socket.AF_INET6:  # like the server's own socket, so an IPv4 listener does not count
                s.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
            s.bind((host, port))
    except (OSError, UnicodeError) as e:  # UnicodeError: text that cannot be a host name
        return e
    return None


def _port_free(host: str, port: int) -> bool:
    return _bind_error(host, port) is None


def _port_taken(error: Exception) -> bool:
    """The port is the problem (in use, reserved or not allowed), not the address."""
    return isinstance(error, OSError) and error.errno in (errno.EADDRINUSE, errno.EACCES, 10048, 10013)


def _port_number(text: str) -> int:
    if text.strip().isdecimal() and 1 <= int(text) <= MAX_PORT:
        return int(text)
    raise argparse.ArgumentTypeError(f'{text!r} is not a port number (1 to {MAX_PORT})')


def _already_running(port: int) -> bool:
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # this PC: never through a proxy
        with opener.open(f'http://127.0.0.1:{port}{PING_PATH}', timeout=1.5) as r:
            return json.loads(r.read().decode()).get('app') == APP_NAME
    except Exception:
        return False


def background_mode(environ=None) -> bool:
    """RULZ_BACKGROUND is 1, true, yes or on (any case): a coding agent is testing the app, so it opens no browser."""
    env = os.environ if environ is None else environ
    return str(env.get('RULZ_BACKGROUND', '')).strip().lower() in ('1', 'true', 'yes', 'on')


def strict_port_message(port: int, environ=None) -> str | None:
    """Set RULZ_STRICT_PORT=1 (the tray launcher does) and a busy port is an error, not a move to the next free one:
    the tray icon watches one port. The message to print, or None when the app may move on."""
    env = os.environ if environ is None else environ
    return f'Port {port} is in use by another program.' if env.get('RULZ_STRICT_PORT') == '1' else None


def _port_candidates(port: int) -> list[int]:
    """The settings port and the next 29, never above 65535 (socket.bind raises OverflowError past it)."""
    return list(range(port, min(port + PORT_SPAN, MAX_PORT + 1)))


def _not_answering_text(folder, port: int) -> str:
    more = len(_port_candidates(port)) - 1
    ports = f'on port {port} or the next {more}' if more else f'on port {port}'
    return (f'{APP_NAME} is already running or starting for this data folder ({folder}), but it did not answer '
            f'{ports}. Close it or wait for it, then try again.')


def _find_running(host: str, port: int) -> int | None:
    """The port on which a running copy answers (this port or the next 29), asked again for up to RUNNING_WAIT
    seconds because the other copy may still be starting. None when none answered. The settings port is always
    asked (on Windows a bind to 127.0.0.1 can succeed while a copy listens on 0.0.0.0); another port nobody listens
    on is skipped without asking (an HTTP ask to a closed port takes about 1.5 s on Windows). Each round asks the
    settings port first, then goes on through the others where the last round stopped, for at most ROUND_TIME
    seconds, so the settings port is asked again every few seconds even when other ports answer slowly."""
    end = time.monotonic() + RUNNING_WAIT
    others = _port_candidates(port)[1:]
    cursor = 0
    while True:
        if _already_running(port):
            return port
        round_end = time.monotonic() + ROUND_TIME
        for _ in range(len(others)):
            if time.monotonic() >= min(round_end, end):
                break
            candidate = others[cursor % len(others)]
            cursor += 1
            if not _port_free(host, candidate) and _already_running(candidate):
                return candidate
        if time.monotonic() >= end:
            return None
        time.sleep(0.5)


RULZ_TRAY_TOKEN_ENV = "RULZ_TRAY_TOKEN"
# taken out of the environment as this module loads, so that the programs this app starts (a console WebUI of
# another app among them) do not get it: only this server answers to it
_RULZ_TRAY_TOKEN = __import__("os").environ.pop(RULZ_TRAY_TOKEN_ENV, "")
_QUIT_LOOPBACK_CLIENTS = ("127.0.0.1", "::1", "::ffff:127.0.0.1")
_QUIT_LOOPBACK_NAMES = ("127.0.0.1", "localhost", "::1")
# a request that came through a proxy or a tunnel (tailscale serve, the vast.ai portal: they connect from 127.0.0.1 too)
_QUIT_PROXY_HEADERS = ("tailscale-user-login", "x-forwarded-for", "x-real-ip", "forwarded", "x-forwarded-host",
                       "x-forwarded-proto", "cf-connecting-ip", "via")


def rulz_quit_allowed(client_host: str, headers, env=None) -> bool:
    """POST /_rulz/quit is for the tray program (rulz_tray.py) that started this server, only: it put a random token in
    the server's environment (RULZ_TRAY_TOKEN) and sends it back as X-RulZ-Tray-Token. Also from this computer only (a
    loopback address and Host name, no proxy headers). No token in the environment (a console start, a vast.ai
    instance): never."""
    import os
    import secrets

    if env is None:
        token = os.environ.get(RULZ_TRAY_TOKEN_ENV) or _RULZ_TRAY_TOKEN
    else:
        token = env.get(RULZ_TRAY_TOKEN_ENV, "")
    if not token or client_host not in _QUIT_LOOPBACK_CLIENTS or any(h in headers for h in _QUIT_PROXY_HEADERS):
        return False
    host = (headers.get("host") or "").strip().lower()
    if host.startswith("["):  # [::1] or [::1]:port, nothing else
        name, _, rest = host[1:].partition("]")
        if rest and not (rest.startswith(":") and rest[1:].isdigit()):
            return False
    else:
        name, colon, port = host.partition(":")
        if colon and not port.isdigit():
            return False
    if name not in _QUIT_LOOPBACK_NAMES:
        return False
    return secrets.compare_digest((headers.get("x-rulz-tray-token") or "").encode(), token.encode())


def _quit_server() -> None:
    from nicegui import app

    app.shutdown()


def rulz_quit_answer(request, shutdown):
    """The answer to POST /_rulz/quit: 403 unless rulz_quit_allowed; else 202, and `shutdown` (a graceful stop: the
    app's shutdown hooks run) a moment later, once the answer has gone out."""
    import threading

    from starlette.responses import JSONResponse

    if not rulz_quit_allowed(request.client.host if request.client else "", request.headers):
        return JSONResponse({"error": "refused"}, status_code=403)
    timer = threading.Timer(0.3, shutdown)
    timer.daemon = True
    timer.start()
    return JSONResponse({"quitting": True}, status_code=202)


def rulz_status(library) -> dict:
    """What the tray supervisor (rulz_tray.py) asks before it quits the app: {"busy", "what", "urls"}. Busy = work that
    ending the app would cut off: a file action (move, copy, rename, delete). A scan or a hashing pass is not busy: it only
    reads, runs on every start (the automatic rescan) and is simply redone next time. Cheap and never raises: whatever
    cannot be read counts as not busy."""
    what: list[str] = []
    try:
        act = library.action_status()
        if act.get('running') and act.get('op') != 'auto-empty':
            what.append('A file action')
    except Exception:  # noqa: BLE001
        pass
    return {'busy': bool(what), 'what': ' and '.join(what), 'urls': []}


def start_rescan(library, delay: float = RESCAN_DELAY) -> threading.Timer:
    """The rescan of every start, `delay` seconds from now: a scan at the same moment as the first page makes that page
    wait (both need the CPU). While a file action or another scan runs (that one may be of one folder only), it is tried
    again later."""

    def rescan() -> None:
        if library.closed or library.settings_status().get('problem'):  # nothing is scanned with settings not read
            return
        try:
            started = library.rescan()
        except ValueError as e:  # a file action runs
            log.info('the rescan at start waits: %s', e)
            started = False
        if not started:
            start_rescan(library, RESCAN_RETRY)

    timer = threading.Timer(delay, rescan)
    timer.daemon = True
    timer.start()
    return timer


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog='rulz-model-library', description=APP_NAME)
    parser.add_argument('--host', default=None, help=f'Interface to listen on (default: {DEFAULT_HOST})')
    parser.add_argument('--port', type=_port_number, default=None, help=f'Port (default: {DEFAULT_PORT})')
    parser.add_argument('--no-browser', action='store_true', help='Do not open a browser window on start')
    parser.add_argument('--version', action='version', version=f'{APP_NAME} {__version__}')
    args = parser.parse_args(argv)
    args.no_browser = args.no_browser or background_mode()  # RULZ_BACKGROUND acts as --no-browser

    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(name)s: %(message)s')
    for noisy in ('httpx', 'httpx2', 'httpcore', 'httpcore2'):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    folder = config.data_dir()
    # One copy per data folder, decided before anything is built: a second copy must not scan, hash or empty.
    try:
        lock = instance.acquire(folder)
    except instance.AlreadyRunning:
        settings, _status = config.read_settings(folder)  # reads only
        port = args.port or settings.port or DEFAULT_PORT
        found = _find_running(args.host or settings.host or DEFAULT_HOST, port)
        if found is not None:
            url = f'http://localhost:{found}'
            print(f'{APP_NAME} is already running at {url} - opening it.')
            if not args.no_browser:
                _open_url(url)
            return
        print(_not_answering_text(folder, port))
        sys.exit(1)
    if lock is None:
        log.warning('no lock on the data folder: a second copy of the app would not be noticed')

    settings, _status = config.read_settings(folder)  # reads only; the Library reads it again and keeps the status
    host = args.host or settings.host or DEFAULT_HOST
    port = args.port or settings.port or DEFAULT_PORT
    url = f'http://localhost:{port}'

    strict = strict_port_message(port)
    if strict and ':' in host:
        print(f'The tray icon can only watch an IPv4 address, not {host}. Change the address in the settings to '
              f'{DEFAULT_HOST}, or start with --console.', file=sys.stderr, flush=True)
        sys.exit(1)
    if not _port_free(host, port):
        error = _bind_error(host, port)
        if error is not None and not _port_taken(error):
            reason = getattr(error, 'strerror', None) or error
            print(f'The app cannot listen on the address {host} ({reason}). Is it still an address of this PC? Change '
                  f'"host" in {folder / "settings.json"} or start with --host {DEFAULT_HOST}.', file=sys.stderr, flush=True)
            sys.exit(1)
        if _already_running(port):  # a copy with another data folder
            print(f'{APP_NAME} is already running at {url} - opening it.')
            if not args.no_browser:
                _open_url(url)
            return
        if strict:
            print(strict, file=sys.stderr, flush=True)
            sys.exit(1)
        for candidate in _port_candidates(port)[1:]:
            if _port_free(host, candidate):
                print(f'Port {port} is busy, using {candidate} instead.')
                port, url = candidate, f'http://localhost:{candidate}'
                break

    # Only the process that holds the instance lock acts on a "Rebuild index" request (at this start, before the index
    # is opened); a run without a lock leaves the request for a start that has one.
    library = Library(allow_index_rebuild=lock is not None)
    closed = {'done': False}

    def close_library() -> None:
        if not closed['done']:
            closed['done'] = True
            library.close()

    try:
        settings = library.settings()

        from nicegui import app, ui

        from .ui import register_pages, theme

        theme.setup()
        register_pages(library)

        if is_loopback_bind(host) and (extra := extra_hosts_from_env()) is not None:
            app.add_middleware(LocalHostOnly, extra=extra)

        @app.get(PING_PATH)
        def ping() -> dict:
            return {'app': APP_NAME, 'version': __version__}

        @app.get('/_rulz/status')
        def status() -> dict:
            return rulz_status(library)

        @app.post('/_rulz/quit')
        def quit_route(request: Request):
            return rulz_quit_answer(request, lambda: _quit_server())  # close_library runs on shutdown

        app.on_shutdown(close_library)
        if library.roots():
            # Bring the index up to date on every start (only new or changed files are read again), once the server is
            # up. On a first start with no folders yet, Library detects them and scans by itself.
            app.on_startup(lambda: start_rescan(library))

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
            language='en-US',  # puts lang on <html>, for a screen reader's voice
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
