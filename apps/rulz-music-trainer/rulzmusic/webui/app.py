"""Entry point of the WebUI: `python webui.py [--host 127.0.0.1] [--port 7880] [--open]`."""
from __future__ import annotations

import argparse
import logging
import socket
import sys
from pathlib import Path
from types import SimpleNamespace

from . import APP_NAME, WEBUI_VERSION, settings, state, vastui
from .vastui import is_local_viewer

DEFAULT_PORT = 7880
PING_PATH = "/api/rulz-ping"
_LoopsStarted = False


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


def rulz_status() -> dict:
    """What the tray supervisor (rulz_tray.py) asks before it quits the WebUI: {"busy", "what", "urls"}. Busy = work
    this process started, which ending it would kill or cut off: a training run, a race, a dataset preparation, an
    encode, a send to a vast.ai instance, Render on this PC. Runs on a vast.ai instance (the Fleet) and the waiting
    queue are not busy. Cheap and never raises: whatever cannot be read counts as not busy."""
    what: list[str] = []
    try:
        st = state.get()
        for job, label in ((st.jobs, "A training run"), (st.race, "A race"), (st.prep, "A dataset preparation"),
                           (st.encoder, "An encode")):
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
    return {"busy": bool(what), "what": " and ".join(what), "urls": []}


def register_pages() -> None:
    """Register the pages and routes with NiceGUI. Safe to call again after NiceGUI's globals were reset (the tests)."""
    from nicegui import app, ui
    from starlette.responses import RedirectResponse

    from . import (compare_page, dataset_page, fleet_page, monitor_page, player, rent_page, settings_page, train_page,
                   wizard_page)
    from .jobs import list_runs

    if not hasattr(app.config, "reconnect_timeout"):
        app.config.reconnect_timeout = 3.0
    ui.add_css(vastui.VAST_CSS, shared=True)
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
    ui.page("/rent")(rent_page.build)
    ui.page("/fleet")(fleet_page.build)  # MT 0.9.0: nothing of it on a vast.ai instance (fleet_page.build checks)
    ui.page("/settings")(settings_page.build)
    ui.page("/readme")(settings_page.build_readme)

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
    if not vastui.on_vast_instance():
        app.on_startup(lambda: vastui.start_loops(not vastui.on_vast_instance()))
        # MT 0.11: notifications and the "when all work is done" action, on this PC only (never on an instance)
        from . import watchers
        app.on_startup(lambda: watchers.start(app))
        app.on_shutdown(watchers.stop)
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
