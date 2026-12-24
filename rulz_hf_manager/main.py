"""Entry point: parses command line options and starts the NiceGUI server."""

from __future__ import annotations

import argparse
import errno
import json
import logging
import os
import socket
import sys
import urllib.request

try:  # the route of POST /_rulz/quit reads its annotation from here
    from starlette.requests import Request
except ImportError:  # (NiceGUI, and with it Starlette, is not installed: the start says so)
    Request = None  # type: ignore[assignment,misc]

from . import APP_NAME, __version__, alerts, config
from .hostcheck import LocalHostOnly, extra_hosts_from_env, is_loopback_bind
from .platform_utils import background_mode, is_wsl, open_url, platform_label

PING_PATH = '/api/rulz-ping'


def _local_url(host: str, port: int) -> str:
    """Where this computer reaches the app: "localhost", or the one address it listens on when that is another one."""
    if host in ('', '0.0.0.0', '::', '127.0.0.1', 'localhost', '::1'):
        host = 'localhost'
    return f'http://[{host}]:{port}' if ':' in host else f'http://{host}:{port}'


def _bind_error(host: str, port: int) -> OSError | None:
    """Why the app cannot listen there; None when it can."""
    def bind(family) -> OSError | None:
        try:
            with socket.socket(family, socket.SOCK_STREAM) as s:
                if sys.platform != 'win32':
                    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s.bind((host, port))
                return None
        except OSError as e:  # taken, or no IPv6 on this computer
            return e
    error = bind(socket.AF_INET6 if ':' in host else socket.AF_INET)
    if isinstance(error, socket.gaierror) and ':' not in host:  # a name with only an IPv6 address (ip6-localhost)
        error = bind(socket.AF_INET6)
    return error


def _port_free(host: str, port: int) -> bool:
    return _bind_error(host, port) is None


def _not_our_address(e: OSError | None) -> bool:
    """It is the address that is wrong (a name nobody has, an address this computer no longer has), not the port."""
    return isinstance(e, socket.gaierror) or (e is not None and e.errno in (errno.EADDRNOTAVAIL, 10049))


def _already_running(port: int, host: str = '127.0.0.1') -> bool:
    return _running_name(port, host) is not None


def _running_name(port: int, host: str) -> str | None:
    """The name under which a running copy answers on this port, or None."""
    # Never through a proxy: it would answer for this computer, and a second copy would start beside the running one.
    opener = None
    names = ['127.0.0.1', '[::1]'] if ':' in host else ['127.0.0.1']
    if '//localhost:' not in _local_url(host, port):  # a copy that listens on this address answers on no other
        names.insert(0, f'[{host}]' if ':' in host else host)
    for name in names:
        try:
            # A plain connect first: 30 free ports asked over HTTP took 0.2 s, and seconds each where a closed port
            # gives no quick refusal.
            socket.create_connection((name.strip('[]'), port), timeout=0.5).close()
            opener = opener or urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(f'http://{name}:{port}{PING_PATH}', timeout=1.5) as r:
                if json.loads(r.read().decode()).get('app') == APP_NAME:
                    return name.strip('[]')
        except Exception:
            continue
    return None


RULZ_TRAY_TOKEN_ENV = "RULZ_TRAY_TOKEN"
# taken out of the environment as this module loads, so that the programs this app starts (a console WebUI of
# another app among them) do not get it: only this server answers to it
_RULZ_TRAY_TOKEN = __import__("os").environ.pop(RULZ_TRAY_TOKEN_ENV, "")
if _RULZ_TRAY_TOKEN:
    alerts.mark_started_by_tray()
_QUIT_LOOPBACK_CLIENTS = ("127.0.0.1", "::1", "::ffff:127.0.0.1")
_QUIT_LOOPBACK_NAMES = ("127.0.0.1", "localhost", "::1")
# a request that came through a proxy or a tunnel (tailscale serve, the vast.ai portal: they connect from 127.0.0.1 too)
_QUIT_PROXY_HEADERS = ("tailscale-user-login", "x-forwarded-for", "x-real-ip", "forwarded", "x-forwarded-host",
                       "x-forwarded-proto", "cf-connecting-ip", "via")


def rulz_quit_allowed(client_host: str, headers, env=None) -> bool:
    """POST /_rulz/quit (and the alerts in GET /_rulz/status) is for the tray program (rulz_tray.py) that started
    this server, only: it put a random token in the server's environment (RULZ_TRAY_TOKEN) and sends it back as
    X-RulZ-Tray-Token. Also from this computer only (a loopback address and Host name, no proxy headers). No token in
    the environment (a console start, a vast.ai instance): never."""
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


def rulz_status() -> dict:
    """What the tray supervisor (rulz_tray.py) asks before it quits the app: {"busy", "what", "urls"}. Busy = a job this
    process runs that ending it would cut off: an upload, a download, a sync, a copy or a delete on the Hub. A follow
    that only watches a transfer on a vast.ai instance is not busy (the transfer keeps going on the instance). Cheap and
    never raises: whatever cannot be read counts as not busy."""
    try:
        from .jobs import manager

        titles = [j.title for j in list(manager.jobs) if j.works_here]
    except Exception:  # noqa: BLE001
        titles = []
    if not titles:
        what = ''
    elif len(titles) == 1:
        what = f'A Hugging Face job ({titles[0]})'
    else:
        what = f'{len(titles)} Hugging Face jobs ({titles[0]} and more)'
    return {'busy': bool(titles), 'what': what, 'urls': []}


def rulz_status_answer(request) -> dict:
    """The answer to GET /_rulz/status: rulz_status(), plus "alerts" for the tray alone (the same proof as for quit):
    the server can be open to the LAN, and alerts hold file and repo names. Never raises."""
    answer = rulz_status()
    try:
        if rulz_quit_allowed(request.client.host if request.client else "", request.headers):
            answer['alerts'] = alerts.recent()
    except Exception:  # noqa: BLE001  (the tray's Quit depends on this answer)
        pass
    return answer


def strict_port_message(port: int, environ=None) -> str | None:
    """Set RULZ_STRICT_PORT=1 (the tray launcher does) and a busy port is an error, not a move to the next free one:
    the tray icon watches one port. The message to print, or None when the app may move on."""
    env = os.environ if environ is None else environ
    return f'Port {port} is in use by another program.' if env.get('RULZ_STRICT_PORT') == '1' else None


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
    args.no_browser = args.no_browser or background_mode()  # RULZ_BACKGROUND acts as --no-browser

    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(name)s: %(message)s')
    for noisy in ('httpx', 'httpx2', 'httpcore', 'httpcore2'):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    host = args.host or settings.host or '127.0.0.1'
    port = args.port or settings.port or 8765
    if not 1 <= port <= 65535:
        where = '--port' if args.port else f'the port in {config.settings_path()}'
        parser.error(f'{where} is {port}: a port must be from 1 to 65535.')
    url = _local_url(host, port)
    if _not_our_address(_bind_error(host, port)):
        print(f'Cannot listen on {host}: it is not an address of this computer. Start with --host 127.0.0.1, or change '
              f'"host" in {config.settings_path()}.', file=sys.stderr, flush=True)
        sys.exit(1)

    def port_free(p: int) -> bool:
        # An IPv6 address can be free beside a copy that listens on 127.0.0.1: that copy is opened, not doubled.
        return _port_free(host, p) and not (':' in host and _already_running(p, host))

    action, chosen = choose_port(port, port_free,
                                 lambda p: _already_running(p, host))
    if action == 'open':  # at the address that answers: a copy on 127.0.0.1 is found from another --host too
        url = _local_url(_running_name(chosen, host) or host, chosen)
        print(f'{APP_NAME} is already running at {url} - opening it.')
        if not args.no_browser:
            open_url(url)
        return
    if chosen != port or not _port_free(host, port):
        message = strict_port_message(port)
        if message:
            print(message, file=sys.stderr, flush=True)
            sys.exit(1)
    if chosen != port:
        print(f'Port {port} is busy, using {chosen} instead.')
        port, url = chosen, _local_url(host, chosen)

    from nicegui import app, ui

    from . import hub, power
    from .jobs import manager
    app.on_shutdown(manager.close)  # first, before those of the pages: no waiting job may start any more
    # (importing them registers the pages)
    from .ui import browser, dashboard, follows, settings_page, storage_page, theme, vast_page  # noqa: F401

    theme.setup()
    manager.on_restored = follows.begin
    app.on_startup(manager.restore)
    app.on_startup(power.start)
    app.on_shutdown(power.stop)

    # Only this computer's own names may reach a server that listens on this computer only (DNS rebinding:
    # see hostcheck.py). Listening on the network is the user's explicit choice and is left open.
    if is_loopback_bind(host) and (extra := extra_hosts_from_env()) is not None:
        app.add_middleware(LocalHostOnly, extra=extra)

    @app.get(PING_PATH)
    def ping() -> dict:
        return {'app': APP_NAME, 'version': __version__}

    @app.get('/_rulz/status')
    def status(request: Request) -> dict:
        return rulz_status_answer(request)

    @app.post('/_rulz/quit')
    def quit_route(request: Request):
        return rulz_quit_answer(request, lambda: _quit_server())

    print(f'\n  {APP_NAME} {__version__} on {platform_label()}')
    print(f'  Open {url} in your browser  (Ctrl+C to stop)\n')
    if not is_loopback_bind(host):
        print('  WARNING: listening on the network. Anyone who can reach this port can use your HF token.\n')

    # NiceGUI's own browser opening does not work from inside WSL; open the Windows browser ourselves.
    show = not args.no_browser and not is_wsl()
    if is_wsl() and not args.no_browser:
        app.on_startup(lambda: open_url(url))

    if not args.no_browser:  # a page is about to open: ask the Hub for what it shows first meanwhile
        hub.prefetch()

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
        # Quit does not wait for a big file on its way to the browser: until that ended, transfers went on, and the
        # tray ends everything after 10 s. With the 6 s of JobManager.close this stays under it.
        timeout_graceful_shutdown=2,
    )


if __name__ == '__main__':
    main()
