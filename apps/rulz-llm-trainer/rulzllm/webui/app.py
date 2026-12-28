"""Entry point of the WebUI: `python webui.py [--host 127.0.0.1] [--port 7890] [--open]`."""
from __future__ import annotations

import argparse
import errno
import gc
import logging
import os
import socket
import sys
from pathlib import Path

try:  # the route of POST /_rulz/quit reads its annotation from here
    from starlette.requests import Request
except ImportError:  # (NiceGUI, and with it Starlette, is not installed: the start says so)
    Request = None  # type: ignore[assignment,misc]

from . import APP_NAME, WEBUI_VERSION, settings, state

DEFAULT_PORT = 7890
PING_PATH = "/api/rulz-ping"


RULZ_TRAY_TOKEN_ENV = "RULZ_TRAY_TOKEN"
# taken out of the environment as this module loads, so that the programs this app starts (a console WebUI of
# another app among them) do not get it: only this server answers to it
_RULZ_TRAY_TOKEN = __import__("os").environ.pop(RULZ_TRAY_TOKEN_ENV, "")
_QUIT_LOOPBACK_CLIENTS = ("127.0.0.1", "::1", "::ffff:127.0.0.1")
_QUIT_LOOPBACK_NAMES = ("127.0.0.1", "localhost", "::1")
# a request that came through a proxy or a tunnel (tailscale serve, a rented GPU's web portal: they connect from
# 127.0.0.1 too)
_QUIT_PROXY_HEADERS = ("tailscale-user-login", "x-forwarded-for", "x-real-ip", "forwarded", "x-forwarded-host",
                       "x-forwarded-proto", "cf-connecting-ip", "via")


def rulz_quit_allowed(client_host: str, headers, env=None) -> bool:
    """POST /_rulz/quit is for the tray program (rulz_tray.py) that started this server, only: it put a random token in
    the server's environment (RULZ_TRAY_TOKEN) and sends it back as X-RulZ-Tray-Token. Also from this computer only (a
    loopback address and Host name, no proxy headers). No token in the environment (a console start, a rented
    GPU): never."""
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
    """What the tray supervisor (rulz_tray.py) asks before it quits the WebUI: {"busy", "what", "urls"}. Busy = a
    process this WebUI started that ending it would kill: a training run, a fit check, an export, a data check, a fit
    plan, a task-scores run. A job found again from its record after a restart is not a child of this process, so it
    is not counted. A run queue that would start another run by itself counts too. Cheap and never raises: whatever
    cannot be read counts as not busy."""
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
    try:
        runner = state.get().runner
        if runner is not None and (text := runner.busy_text()):
            what.append(text)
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
        if st.jobs.is_running() or list_runs(st.output_root()) or st.queue.peek()["entries"]:
            return RedirectResponse("/monitor")
        return RedirectResponse("/data")

    ui.page("/data")(data_page.build)
    ui.page("/train")(train_page.build)
    ui.page("/monitor")(monitor_page.build)
    ui.page("/compare")(compare_page.build)
    ui.page("/export")(export_page.build)
    ui.page("/settings")(settings_page.build)
    app.on_shutdown(_save_form)

    @app.get(PING_PATH)
    def ping() -> dict:
        return {"app": APP_NAME, "version": WEBUI_VERSION}

    @app.get("/_rulz/status")
    def status() -> dict:
        return rulz_status()

    @app.post("/_rulz/quit")
    def quit_route(request: Request):
        return rulz_quit_answer(request, lambda: _quit_server())


def _save_form() -> None:
    """What was typed since the pages last saved the form is kept too."""
    if state._state is not None:  # noqa: SLF001
        state._state.save_form()  # noqa: SLF001


def _quit_server() -> None:
    from nicegui import app

    app.shutdown()


def favicon() -> Path | None:
    icon = settings.package_root() / "assets" / "icon.png"
    return icon if icon.is_file() else None


def _port_error(host: str, port: int) -> str | None:
    """Why the server cannot listen on `host`:`port`, or None when it can. A name with an IPv4 address (localhost) is
    tried on that one; an IPv6 address such as ::1 on an IPv6 socket."""
    try:
        found = socket.getaddrinfo(host or None, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE)
        family, _type, _proto, _name, address = min(found, key=lambda f: f[0] != socket.AF_INET)
        with socket.socket(family, socket.SOCK_STREAM) as s:
            if sys.platform != "win32":
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if family == socket.AF_INET6:
                s.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)  # as asyncio's server binds "::"
            s.bind(address)
        return None
    except OSError as e:
        if isinstance(e, socket.gaierror) or e.errno in (errno.EADDRNOTAVAIL, errno.EAFNOSUPPORT):
            return f"Cannot listen on {host}: it is not an address of this computer ({e})."
        return f"Port {port} on {host} is busy. Pick another with --port."


def background_mode(environ=None) -> bool:
    """RULZ_BACKGROUND is 1, true, yes or on (any case): a coding agent is testing the app, so --open opens no browser."""
    env = os.environ if environ is None else environ
    return str(env.get("RULZ_BACKGROUND", "")).strip().lower() in ("1", "true", "yes", "on")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="webui.py", description=f"{APP_NAME} WebUI")
    parser.add_argument("--host", default="127.0.0.1", help="interface to listen on (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"port (default {DEFAULT_PORT})")
    parser.add_argument("--open", action="store_true", help="open the WebUI in the browser on start")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:  # Linux would wrap 78900 to 13364 and listen there
        parser.error(f"the port must be from 1 to 65535, got {args.port}")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpcore", "watchfiles"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    error = _port_error(args.host, args.port)
    if error:
        print(error, file=sys.stderr)
        raise SystemExit(1)

    # The garbage collector rests while NiceGUI and the pages load: they are about a hundred thousand new objects, all
    # of them kept, and the collections they set off look through them again and again.
    collecting = gc.isenabled()
    gc.disable()
    from nicegui import app, ui

    from . import theme
    from .hostcheck import LocalHostOnly, extra_hosts_from_env, is_loopback_bind
    from .train_queue import QueueRunner

    st = state.get()
    st.host, st.port = args.host, args.port
    theme.setup()
    register_pages()
    st.runner = QueueRunner(st, st.queue)
    app.on_startup(st.runner.start)
    app.on_shutdown(st.runner.close)
    # A server that listens on this computer only answers only this computer's own names (DNS rebinding).
    if is_loopback_bind(args.host) and (extra := extra_hosts_from_env()) is not None:
        app.add_middleware(LocalHostOnly, extra=extra)

    # localhost can mean 127.0.0.1 only, where a server on an IPv6 address does not answer
    name = f"[{'::1' if args.host == '::' else args.host}]" if ":" in args.host else "localhost"
    url = f"http://{name}:{args.port}"
    print(f"\n  {APP_NAME} WebUI {WEBUI_VERSION}\n  Open {url} in your browser  (Ctrl+C to stop)\n")
    if not is_loopback_bind(args.host):
        print("  WARNING: listening on the network. Anyone who can reach this port can start training runs on this "
              "computer and read its data folders.\n")
    if collecting:
        gc.freeze()  # (what is loaded by now is left out of the later collections as well)
        gc.enable()
    ui.run(host=args.host, port=args.port, title=APP_NAME, favicon=favicon(), dark=theme.saved_dark(), reload=False,
           show=args.open and not background_mode(), show_welcome_message=False, reconnect_timeout=10.0)


if __name__ == "__main__":
    main()
