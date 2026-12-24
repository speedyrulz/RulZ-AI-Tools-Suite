"""Entry point of the WebUI: `python webui.py [--host 127.0.0.1] [--port 7880] [--open]`."""
from __future__ import annotations

import argparse
import errno
import logging
import os
import socket
import sys
from pathlib import Path
from types import SimpleNamespace

try:  # the route of POST /_rulz/quit reads its annotation from here
    from starlette.requests import Request
except ImportError:  # (NiceGUI, and with it Starlette, is not installed: the start says so)
    Request = None  # type: ignore[assignment,misc]

from . import APP_NAME, WEBUI_VERSION, settings, state, vastui
from .vastui import is_local_viewer

DEFAULT_PORT = 7880
PING_PATH = "/api/rulz-ping"


def _kit_card(title: str = "", icon: str = "", hint: str = "", classes: str = ""):
    from nicegui import ui

    c = ui.card().classes(f"rulz-card w-full gap-3 p-4 {classes}").props("flat")
    if title:
        with c:
            with ui.row().classes("items-center gap-2 no-wrap w-full"):
                if icon:
                    ui.icon(icon).classes("rz-sec-icon")
                with ui.column().classes("gap-0"):
                    ui.label(title).classes("rz-card-title")
                    if hint:
                        ui.label(hint).classes("rz-hint")
    return c


def _kit_hint(text: str = "", warn: bool = False):
    from nicegui import ui

    return ui.label(text).classes("rz-hint" + (" rz-warn" if warn else ""))


def _while_connected(callback):
    from nicegui import ui

    client = getattr(ui.context, "client", None)
    return lambda: callback() if not getattr(client, "is_deleted", False) else None


def _goto(target: str) -> None:
    from nicegui import ui

    from . import frame as frame_mod

    by_name = {label: path for label, _ic, path, _k in frame_mod.PAGES}
    by_key = {key: path for _l, _ic, path, key in frame_mod.PAGES}
    dest = by_name.get(target) or by_key.get(target.lower()) or (target if target.startswith("/") else f"/{target.lower()}")
    ui.navigate.to(dest)


def _page_label(active: str) -> str:
    from . import frame as frame_mod

    for label, _ic, _path, key in frame_mod.PAGES:
        if active in (key, label):
            return label
    return active


def build_kit(active: str = "", local: bool | None = None) -> SimpleNamespace:
    """The Music Trainer kit for vastui (from widgets, theme and frame; no resume_queue)."""
    from nicegui import ui

    from . import frame as frame_mod
    from . import license_dialog, theme, widgets

    if local is None:
        try:  # Client.request raises RuntimeError (not AttributeError) when the page has no request (a test page)
            req = getattr(ui.context, "client", None).request
        except (AttributeError, RuntimeError):
            req = None
        if req is None or (getattr(req, "client", None) and getattr(req.client, "host", "") == "testclient"):
            local = True
        else:
            local = is_local_viewer(req)
    return SimpleNamespace(
        card=_kit_card,
        section_card=widgets.card,
        hint=_kit_hint,
        button=theme.button,
        confirm=frame_mod.confirm,
        goto=_goto,
        current_tab=lambda: _page_label(active),
        current_page=lambda: active,
        root=settings.app_dir(),
        output_root=lambda: state.get().settings.effective_output_dir(),  # MT: where the WebUI's run folders are
        version=WEBUI_VERSION,
        run_estimate=lambda *args: state.get().run_estimate(*args),
        while_connected=_while_connected,
        local=bool(local),
        get_run_on=lambda: state.get().run_on,
        set_run_on=lambda v: setattr(state.get(), "run_on", v),
        sa3_license_accepted=lambda: bool(state.get().settings.sa3_license_accepted),
        open_license_dialog=lambda: license_dialog.open_license_dialog(state.get()),
    )


def make_vast_ui(active: str = "", local: bool | None = None) -> vastui.VastUI | None:
    """A VastUI for one page, or None when running on a vast.ai instance (VAST_INSTANCE / CONTAINER_ID)."""
    if vastui.on_vast_instance():
        return None
    return vastui.VastUI(build_kit(active, local=local))


def _own_process_alive(job) -> bool:
    """True while a process this WebUI started for `job` is still running. A job found again from its record after a
    restart is not counted: it is not a child of this process, so Quit would not end it."""
    proc = getattr(job, "_proc", None) or getattr(job, "proc", None)
    return proc is not None and proc.poll() is None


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
    """What the tray supervisor (rulz_tray.py) asks before it quits the WebUI: {"busy", "what", "urls"}. Busy = work
    this process started, which ending it would kill or cut off: a training run, a race, a dataset preparation, an
    encode, a send to a vast.ai instance, Render on this PC, a Compare export (Keep this one), a Fleet download to this
    computer. Runs on a vast.ai instance (the Fleet) and the waiting queue are not busy. Cheap and never raises:
    whatever cannot be read counts as not busy."""
    what: list[str] = []
    try:
        st = state.get()
        for job, label in ((st.jobs, "A training run"), (st.race, "A race"), (st.prep, "A dataset preparation"),
                           (st.encoder, "An encode"), (st.tryit, "A Try it render")):
            if _own_process_alive(job):
                what.append(label)
    except Exception:  # noqa: BLE001
        pass
    try:
        mgr = getattr(vastui.SERVICES, "manager", None)
        if mgr is not None and len(mgr.sends(active=True)) > 0:
            what.append("A send to a vast.ai instance")
    except Exception:  # noqa: BLE001
        pass
    try:
        fleet_page = sys.modules.get(f"{__package__}.fleet_page")
        helpers = getattr(fleet_page, "RENDER_HELPERS", None)
        if helpers is not None and any(helpers.running(i) for i in list(helpers._procs)):
            what.append("Render on this PC")
    except Exception:  # noqa: BLE001
        pass
    try:
        compare_page = sys.modules.get(f"{__package__}.compare_page")
        exports = getattr(compare_page, "exports_running", None)
        if callable(exports) and exports() > 0:
            what.append("A Compare export")
    except Exception:  # noqa: BLE001
        pass
    try:
        fleet = getattr(vastui.SERVICES, "fleet", None)  # only a Fleet already made: asking must not make one
        downloads = getattr(fleet, "downloads", None)
        if callable(downloads) and any(isinstance(e, dict) and e.get("state") not in ("done", "failed")
                                       for e in list(downloads() or [])):
            what.append("A Fleet download")
    except Exception:  # noqa: BLE001
        pass
    return {"busy": bool(what), "what": " and ".join(what), "urls": []}


def register_pages() -> None:
    """Register the pages and routes with NiceGUI. Safe to call again after NiceGUI's globals were reset (the tests)."""
    from nicegui import app, ui
    from starlette.responses import RedirectResponse

    from . import (compare_page, dataset_page, fleet_page, monitor_page, player, rent_page, settings_page, train_page,
                   tryit_page, wizard_page)
    from .jobs import has_runs

    if not hasattr(app.config, "reconnect_timeout"):
        app.config.reconnect_timeout = 3.0
    ui.add_css(vastui.VAST_CSS, shared=True)
    player.register_routes()
    compare_page.register_routes()

    @ui.page("/")
    def index():
        st = state.get()
        if st.jobs.is_running() or has_runs(st.output_root()):
            return RedirectResponse("/monitor")
        return RedirectResponse("/wizard")

    ui.page("/wizard")(wizard_page.build)
    ui.page("/dataset")(dataset_page.build)
    ui.page("/train")(train_page.build)
    ui.page("/monitor")(monitor_page.build)
    ui.page("/compare")(compare_page.build)
    ui.page("/tryit")(tryit_page.build)
    ui.page("/rent")(rent_page.build)
    ui.page("/fleet")(fleet_page.build)  # MT 0.9.0: nothing of it on a vast.ai instance (fleet_page.build checks)
    ui.page("/settings")(settings_page.build)
    ui.page("/readme")(settings_page.build_readme)
    shots = settings.package_root() / "docs" / "screenshots"
    if shots.is_dir():  # the README's pictures
        app.add_static_files("/docs/screenshots", shots)

    @app.get(PING_PATH)
    def ping() -> dict:
        return {"app": APP_NAME, "version": WEBUI_VERSION}

    @app.get("/_rulz/status")
    def status() -> dict:
        return rulz_status()

    @app.post("/_rulz/quit")
    def quit_route(request: Request):
        return rulz_quit_answer(request, lambda: _quit_server())


def _quit_server() -> None:
    from nicegui import app

    app.shutdown()


def favicon() -> Path | None:
    icon = settings.package_root() / "assets" / "icon.png"
    return icon if icon.is_file() else None


def _port_free(host: str, port: int) -> bool:
    """Whether the server can listen on every address of `host`, as it will. OSError: `host` is not a name or address
    of this computer."""
    found, missing = False, OSError(errno.EADDRNOTAVAIL, os.strerror(errno.EADDRNOTAVAIL))
    for family, kind, proto, _, address in socket.getaddrinfo(host or None, port, type=socket.SOCK_STREAM,
                                                              flags=socket.AI_PASSIVE):
        try:
            s = socket.socket(family, kind, proto)
        except OSError:  # no IPv6 here
            continue
        with s:
            if sys.platform != "win32":
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if family == socket.AF_INET6:
                s.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
            try:
                s.bind(address)
                found = True
            except OSError as e:
                if e.errno != errno.EADDRNOTAVAIL:
                    return False
                missing = e  # another computer's address, or "localhost" as ::1 without IPv6
    if not found:
        raise missing
    return True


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

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpcore", "watchfiles"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if not 1 <= args.port <= 65535:
        parser.error(f"--port must be between 1 and 65535, not {args.port}")
    try:
        free = _port_free(args.host, args.port)
    except OSError as e:  # an unknown name, or another computer's address
        print(f"--host {args.host} is not an address this computer can listen on: {e}", file=sys.stderr)
        raise SystemExit(1)
    if not free:
        print(f"Port {args.port} on {args.host} is busy. Pick another with --port.", file=sys.stderr)
        raise SystemExit(1)

    from nicegui import app, ui

    from . import theme
    from .hostcheck import LocalHostOnly, extra_hosts_from_env, is_loopback_bind

    st = state.get()
    st.host, st.port = args.host, args.port
    theme.setup()
    register_pages()
    if not vastui.on_vast_instance():
        app.on_startup(lambda: vastui.start_loops(not vastui.on_vast_instance()))
        # MT 0.11: notifications and the "when all work is done" action, on this PC only (never on an instance)
        from . import watchers
        app.on_startup(lambda: watchers.start(app))
        app.on_shutdown(watchers.stop)
    # A server that listens on this computer only answers only this computer's own names (DNS rebinding).
    if is_loopback_bind(args.host) and (extra := extra_hosts_from_env()) is not None:
        app.add_middleware(LocalHostOnly, extra=extra)

    url = f"http://{'[::1]' if args.host == '::1' else 'localhost'}:{args.port}"
    print(f"\n  {APP_NAME} WebUI {WEBUI_VERSION}\n  Open {url} in your browser  (Ctrl+C to stop)\n")
    if not is_loopback_bind(args.host):
        print("  WARNING: listening on the network. Anyone who can reach this port can start training runs on this "
              "computer and read its audio folders.\n")
    ui.run(host=args.host, port=args.port, title=APP_NAME, favicon=favicon(), dark=theme.saved_dark(), reload=False,
           show=args.open and not background_mode(), show_welcome_message=False, reconnect_timeout=10.0)


if __name__ == "__main__":
    main()
