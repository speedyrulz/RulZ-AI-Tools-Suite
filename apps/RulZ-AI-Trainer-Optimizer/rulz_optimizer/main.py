"""Entry point: parses command line options and starts the NiceGUI server."""

from __future__ import annotations

import argparse
import errno
import json
import logging
import os
import socket
import sys
import threading
import urllib.request

from . import APP_NAME, __version__, hostcheck, settings

PING_PATH = "/api/rulz-ping"
DEFAULT_PORT = 8775


def _bare_host(host: str) -> str:
    """The listen address as the server takes it: "[::1]" -> "::1" (uvicorn wants IPv6 without brackets)."""
    v = (host or "").strip()
    if v.startswith("[") and v.endswith("]"):
        v = v[1:-1].strip()
    return v


def _is_ipv6(host: str) -> bool:
    return ":" in host


def _local_url(host: str, port: int, name: str | None = None) -> str:
    """Base URL to reach the server from this PC. The default and wildcard addresses are reached on loopback (`name`,
    else 127.0.0.1; "::" on [::1]); any other address on itself, IPv6 in brackets with a zone id as %25."""
    if host == "::":
        target = "[::1]"
    elif _is_ipv6(host):
        target = "[" + host.replace("%", "%25") + "]"
    elif host in ("", "0.0.0.0", "127.0.0.1", "localhost"):
        target = name or "127.0.0.1"
    else:
        target = host
    return f"http://{target}:{port}"


def _bind_error(host: str, port: int) -> OSError | None:
    """Why this app cannot listen on host:port, or None when it can."""
    family = socket.AF_INET6 if _is_ipv6(host) else socket.AF_INET
    try:
        s = socket.socket(family, socket.SOCK_STREAM)
    except OSError as e:  # no IPv6 on this PC
        return e
    with s:
        if sys.platform != "win32":
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if family == socket.AF_INET6 and hasattr(socket, "IPV6_V6ONLY"):
            try:  # like the server's own socket (asyncio sets IPv6-only), so an IPv4 listener does not count
                s.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
            except OSError:
                pass
        try:
            s.bind((host, port))
            return None
        except OSError as e:
            return e


def _port_free(host: str, port: int) -> bool:
    return _bind_error(host, port) is None


def _in_use(error: OSError) -> bool:
    """Is it the port that is taken (on Windows also one held exclusively or reserved), not the address?"""
    if sys.platform == "win32" and error.errno in (errno.EACCES, 10013):
        return True
    return error.errno in (errno.EADDRINUSE, 10048)


def _port_number(text: str) -> int:
    if text.strip().isdecimal() and 1 <= int(text) <= 65535:
        return int(text)
    raise argparse.ArgumentTypeError(f"{text!r} is not a port number (1 to 65535)")


def background_mode(environ=None) -> bool:
    """RULZ_BACKGROUND is 1, true, yes or on (any case): a coding agent is testing the app, so it opens no browser."""
    env = os.environ if environ is None else environ
    return str(env.get("RULZ_BACKGROUND", "")).strip().lower() in ("1", "true", "yes", "on")


def strict_port_message(port: int, environ=None) -> str | None:
    """Set RULZ_STRICT_PORT=1 (the tray launcher does) and a busy port is an error, not a move to the next free one:
    the tray icon watches one port. The message to print, or None when the app may move on."""
    env = os.environ if environ is None else environ
    return f"Port {port} is in use by another program." if env.get("RULZ_STRICT_PORT") == "1" else None


def _already_running(port: int, host: str = "127.0.0.1") -> bool:
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never ask a proxy for this PC
        with opener.open(f"{_local_url(host, port)}{PING_PATH}", timeout=1.5) as r:
            return json.loads(r.read().decode()).get("app") == APP_NAME
    except Exception:  # noqa: BLE001
        return False


READ_AHEAD_SECONDS = 0.2  # after the server's start, which would wait for it otherwise


def _read_ahead() -> None:
    """Read the knowledge files (over 100 ms) and look for the AI programs while the browser opens, not when it asks for
    the first page. Both remember their answer; a page that comes sooner reads them itself, as without this."""
    from . import advisor
    from .ui import common

    def read() -> None:
        common.get_knowledge()
        advisor.available()

    timer = threading.Timer(READ_AHEAD_SECONDS, read)
    timer.daemon = True
    timer.start()


LARGE_BLOCK = 1024 * 1024  # bytes


def _give_back_large_blocks() -> bool:
    """Linux (glibc): memory of LARGE_BLOCK and more goes back to the system as soon as it is free. By default glibc
    raises that limit to 32 MB as pictures are decoded, and each thread then keeps its freed ones: 200 MB and more after
    a scan of 16 MP PNG files, for as long as the app runs. Windows gives large blocks back by itself."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        import ctypes
        m_mmap_threshold = -3  # malloc.h
        return ctypes.CDLL(None).mallopt(m_mmap_threshold, LARGE_BLOCK) == 1
    except (ImportError, OSError, AttributeError):  # a libc without mallopt
        return False


def main(argv: list[str] | None = None) -> None:
    cfg = settings.get()
    parser = argparse.ArgumentParser(prog="rulz-ai-trainer-optimizer", description=APP_NAME)
    parser.add_argument("--host", default=None, help=f"Interface to listen on (default: {cfg.host})")
    parser.add_argument("--port", type=_port_number, default=None, help=f"Port (default: {cfg.port or DEFAULT_PORT})")
    parser.add_argument("--no-browser", action="store_true", help="Do not open a browser window on start")
    parser.add_argument("--version", action="version", version=f"{APP_NAME} {__version__}")
    args = parser.parse_args(argv)
    args.no_browser = args.no_browser or background_mode()  # RULZ_BACKGROUND acts as --no-browser

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpx2", "httpcore", "httpcore2"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    # a blank address would mean every network interface: only an explicit 0.0.0.0 or :: may do that
    host = _bare_host(args.host) or _bare_host(cfg.host) or "127.0.0.1"
    port = args.port or cfg.port or DEFAULT_PORT
    url = _local_url(host, port, "localhost")

    error = _bind_error(host, port)
    if error is not None and not _in_use(error):
        print(f"Cannot listen on {host}, port {port}: {error.strerror or error}. Is it still an address of this PC? "
              f"Change \"host\" in {settings.settings_path()} or start with --host 127.0.0.1.", file=sys.stderr, flush=True)
        sys.exit(1)
    if error is not None:
        # an earlier start may have fallen back to a later port: look for it on the whole fallback range
        running = next((p for p in range(port, min(port + 30, 65536))
                        if not _port_free(host, p) and _already_running(p, host)), None)
        if running is not None:
            url = _local_url(host, running, "localhost")
            print(f"{APP_NAME} is already running at {url} - opening it.")
            if not args.no_browser:
                import webbrowser
                webbrowser.open(url)
            return
        message = strict_port_message(port)
        if message:
            print(message, file=sys.stderr, flush=True)
            sys.exit(1)
        for candidate in range(port + 1, min(port + 30, 65536)):
            if _port_free(host, candidate):
                print(f"Port {port} is busy, using {candidate} instead.")
                port, url = candidate, _local_url(host, candidate, "localhost")
                break

    _give_back_large_blocks()

    from nicegui import app, ui

    hostcheck.install(app, host)  # DNS rebinding: on loopback only loopback Host headers are answered

    from .ui import advisor_page, knowledge_page, recommend_page, runs_page, settings_page, theme  # noqa: F401
    from .ui import common

    theme.setup()
    common.register_routes()

    app.on_startup(_read_ahead)

    @app.get(PING_PATH)
    def ping() -> dict:
        return {"app": APP_NAME, "version": __version__}

    @ui.page("/")
    def index() -> None:
        common.build_main_page()

    print(f"\n  {APP_NAME} {__version__}")
    print(f"  Open {url} in your browser  (Ctrl+C to stop)\n")
    if not hostcheck.is_loopback(host):
        print("  WARNING: listening on the network. Anyone who can reach this port can read your run folders "
              "and start the AI helpers. The Host header check is off.\n")

    ui.run(
        host=host,
        port=port,
        title=APP_NAME,
        favicon=theme.FAVICON,
        dark=theme.saved_dark(),
        language="en-US",  # <html lang>: a screen reader reads the page in English
        reload=False,
        show=not args.no_browser,
        show_welcome_message=False,
        reconnect_timeout=10.0,
    )


if __name__ == "__main__":
    main()
