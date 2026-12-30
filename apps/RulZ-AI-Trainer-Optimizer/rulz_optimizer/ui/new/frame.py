"""The new look's frame (0.39.0 preview): the left rail with Recommend, Runs, Ask AI and Knowledge, the recent runs,
the running card, the trainer card and the foot; and the pieces the pages use for their headers. The pages keep their
own content, so every action behaves the same in both looks; the rail drives the same tabs as the old tab strip.
"""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path
from typing import Any, Callable

from nicegui import run, ui

from ... import bridge, settings
from .. import common
from ..theme import STATIC, STATIC_URL
from . import style
from .icons import svg

log = logging.getLogger("rulz_optimizer")

TICK_SECONDS = 1.0  # the running card
TRAINER_SECONDS = 30.0  # how often the trainer card asks whether the WebUI answers
RECENT_MAX = 5

PLACES = (  # (tab key, name, icon)
    ("recommend", "Recommend", "sliders-horizontal"),
    ("runs", "Runs", "chart-line"),
    ("advisor", "Ask AI", "sparkles"),
    ("knowledge", "Knowledge", "book-open"),
)
PLACE_NAMES = {key: name for key, name, _icon in PLACES} | {"settings": "Settings"}


def remember_run(path: str) -> None:
    """Put a run folder first in the rail's recent runs (kept in settings.json, five at most). The caller saves."""
    s = settings.get()
    recent = [p for p in (s.recent_runs if isinstance(s.recent_runs, list) else []) if isinstance(p, str) and p != path]
    s.recent_runs = [path, *recent][:RECENT_MAX]


def elapsed(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 60}:{seconds % 60:02d}"


def trainer_status() -> tuple[str, str, str]:
    """(dot, name line, detail) for the trainer card: found and its version, whether the WebUI answers. Blocking."""
    from ..common import get_trainer
    trainer = get_trainer()
    if trainer is None:
        return "", "Trainer not found", "Set its folder in Settings."
    version = getattr(trainer, "version", None)
    name = f"RulZ AI Trainer {version}" if version else "RulZ AI Trainer"
    try:
        up = bridge.webui_running()
    except Exception:  # noqa: BLE001
        up = False
    return ("rz-ok-dot" if up else ""), name, ("WebUI running" if up else "WebUI not running")


class NewFrame:
    """The rail and top bar of one page in the new look, kept up to date while the page is open."""

    def __init__(self, state: Any, switch_look: Callable[[bool], Any]) -> None:
        self.state = state
        self.switch_look = switch_look
        self.places: dict[str, Any] = {}
        self.settings_buttons: list[Any] = []
        self._recent: Any = None
        self._recent_sig: Any = None
        self._run_card: Any = None
        self._run_title: Any = None
        self._run_sub: Any = None
        self._rings: list[tuple[Any, Any]] = []
        self._place_of_newest = ""
        self._trainer: tuple[Any, Any, Any, Any] | None = None
        self._trainer_card: Any = None
        self._zoom_slider: Any = None
        self._zoom_label: Any = None

    # ------------------------------------------------------------------ build

    def build(self) -> None:
        ui.html('<a class="rz-skip" href="#rz-page">Skip to the page</a>', sanitize=False)
        self._build_topbar()
        self._build_rail()
        tabs = self.state.tabs
        if tabs is not None:
            tabs.on_value_change(lambda e: self.set_current(e.value))
            self.set_current(tabs.value)
        # Esc closes a side panel; it must work while a button has focus too
        ui.keyboard(on_key=self._on_key, ignore=["input", "select", "textarea"])
        ui.timer(TICK_SECONDS, self.tick)
        ui.timer(0.2, self.refresh_trainer, once=True)
        ui.timer(TRAINER_SECONDS, common.weak_call(self.refresh_trainer))  # state.frame holds this object

    def _mark(self) -> None:
        if (STATIC / "icon.png").is_file():
            ui.element("img").props(f'src="{STATIC_URL}/icon.png" alt=""').classes("rz-mark")
        else:
            ui.label("R").classes("rz-mark").props("aria-hidden=true")

    def _icon_button(self, icon: str, label: str, on_click: Callable[..., Any], classes: str = "") -> Any:
        with ui.button(on_click=on_click, color=None).props(f'flat aria-label="{label}"').classes(classes) as b:
            ui.html(svg(icon), sanitize=False)
            ui.tooltip(label)
        return b

    def _theme_button(self) -> Any:
        look = self.state.look
        with ui.button(on_click=look.toggle if look else None, color=None) \
                .props('flat aria-label="Switch between dark and light theme"') as b:
            ui.html(f'<span class="rz-dark-only">{svg("sun")}</span>', sanitize=False)
            ui.html(f'<span class="rz-light-only">{svg("moon")}</span>', sanitize=False)
            ui.tooltip("Switch between dark and light theme")
        return b

    def _settings_button(self) -> Any:
        b = self._icon_button("settings", "Settings", lambda: self.go("settings"))
        self.settings_buttons.append(b)
        return b

    def _ring(self) -> Any:
        with ui.element("button").classes("rz-run-ring").props('type=button aria-label="Working"') as box:
            ring = ui.circular_progress(value=None, show_value=False, size="40px", color="primary") \
                .props('indeterminate aria-hidden=true')
            tip = ui.tooltip("").classes("rz-rail-tip")
        box.on("click", lambda _=None: self.go(self._place_of_newest or "recommend"))
        box.set_visibility(False)
        self._rings.append((box, tip))
        return box

    def _build_topbar(self) -> None:
        """Under 700px wide: the mark, the name and the foot's buttons in a 48px bar (the places go to the bottom)."""
        with ui.element("header").classes("rz-topbar"):
            self._mark()
            ui.label("AI Trainer Optimizer").classes("rz-app")
            self._ring()
            self._theme_button()
            self._settings_button()

    def _build_rail(self) -> None:
        with ui.element("nav").classes("rz-rail").props('aria-label="Places"'):
            with ui.element("div").classes("rz-brand-row") as brand:
                self._mark()
                with ui.element("div").classes("rz-brand-name rz-wide-only"):
                    ui.label("AI Trainer Optimizer").classes("rz-app")
            brand.on("click", lambda _=None: self.go("recommend"))
            with ui.element("div").classes("rz-places"):
                for key, name, icon in PLACES:
                    with ui.element("button").classes("rz-place").props(f'type=button aria-label="{name}"') as row:
                        ui.html(svg(icon, 24), sanitize=False)
                        ui.label(name).classes("rz-place-name rz-wide-only")
                        ui.tooltip(name).classes("rz-rail-tip").props('anchor="center right" self="center left"')
                    row.on("click", lambda _=None, k=key: self.go(k))
                    self.places[key] = row
            self._recent = ui.element("div").classes("rz-pins rz-wide-only").props('role=group aria-label="Recent runs"')
            self.render_recent()
            ui.element("div").classes("rz-rail-fill")
            self._build_run_card()
            self._build_trainer_card()
            with ui.element("div").classes("rz-foot"):
                self._theme_button()
                self._settings_button()

    # ------------------------------------------------------------------ places

    def go(self, key: str) -> None:
        self.state.goto(key)
        self.set_current(key)

    def set_current(self, key: Any) -> None:
        for k, row in self.places.items():
            if k == key:
                row.classes(add="rz-current")
                row.props("aria-current=page")
            else:
                row.classes(remove="rz-current")
                row.props(remove="aria-current")
        for b in self.settings_buttons:
            b.classes(add="rz-current") if key == "settings" else b.classes(remove="rz-current")
        self.render_recent()

    def shown(self, new: bool) -> None:
        """The page switched looks (switch_look): bring the rail up to date."""
        if new:
            self.set_current(getattr(self.state.tabs, "value", None))
            self.tick()

    # ------------------------------------------------------------------ recent runs

    def render_recent(self) -> None:
        if self._recent is None:
            return
        s = settings.get()
        recent = [p for p in (s.recent_runs if isinstance(s.recent_runs, list) else []) if isinstance(p, str)]
        open_path = str(getattr(self.state.run, "path", "") or "")
        on_runs = getattr(self.state.tabs, "value", None) == "runs"
        sig = (tuple(recent), open_path, on_runs)
        if sig == self._recent_sig:
            return
        self._recent_sig = sig
        self._recent.clear()
        self._recent.set_visibility(bool(recent))
        with self._recent:
            if not recent:
                return
            ui.label("Recent runs").classes("rz-rail-label")
            for path in recent:
                name = Path(path).name or path
                with ui.element("button").classes("rz-pin") \
                        .props('type=button') as row:
                    row.props["aria-label"] = f"Open run {name}"  # set as it is: a property is not read as HTML
                    ui.html(svg("history", 16), sanitize=False)
                    ui.label(name).classes("rz-pin-name")
                    ui.tooltip(path)
                row.on("click", lambda _=None, p=path: self.open_recent(p))
                if on_runs and open_path and _same(open_path, path):
                    row.classes("rz-current").props("aria-current=page")

    def open_recent(self, path: str) -> Any:
        self.go("runs")
        if self.state.open_run is not None:
            return self.state.open_run(path)
        return None

    # ------------------------------------------------------------------ the running card

    def _build_run_card(self) -> None:
        """What this page waits for (a scan, a dataset check, an AI question, a queue). A click goes to its tab. Left
        out while nothing runs."""
        with ui.element("button").classes("rz-run-card rz-wide-only") \
                .props('type=button') as card:
            # only the title is announced: the line under it counts seconds
            self._run_title = ui.label("").classes("rz-run-title").props("role=status")
            ui.linear_progress(value=None, show_value=False).props("indeterminate rounded size=6px")
            self._run_sub = ui.label("").classes("rz-run-sub")
        card.on("click", lambda _=None: self.go(self._place_of_newest or "recommend"))
        card.set_visibility(False)
        self._run_card = card
        self._ring()

    def tick(self) -> None:
        from ..common import waiting_for
        try:
            cid = ui.context.client.id
        except Exception:  # noqa: BLE001
            return
        items = waiting_for(cid)
        on = bool(items)
        if self._run_card is not None and self._run_card.visible != on:
            self._run_card.set_visibility(on)
        for box, _tip in self._rings:
            if box.visible != on:
                box.set_visibility(on)
        self.render_recent()
        if not on:
            return
        newest = items[-1]
        self._place_of_newest = newest.place
        title = newest.label if len(items) == 1 else f"{len(items)} running"
        where = PLACE_NAMES.get(newest.place, "")
        sub = elapsed(time.monotonic() - newest.started) + (f" · {where}" if where else "")
        if len(items) > 1:
            sub = f"{newest.label} · {sub}"
        self._run_title.set_text(title)
        self._run_sub.set_text(sub)
        for box, tip in self._rings:
            tip.set_text(f"{title} ({sub})")
            name = f"{title}. Open {where}" if where else title  # without the seconds, which would be read out again
            if box.props.get("aria-label") != name:
                box.props["aria-label"] = name

    # ------------------------------------------------------------------ the trainer card

    def _build_trainer_card(self) -> None:
        with ui.element("button").classes("rz-trainer").props('type=button') as card:
            dot = ui.element("span").classes("rz-dot")
            with ui.element("div").classes("rz-wide-only"):
                name = ui.label("RulZ AI Trainer").classes("rz-trainer-name")
                detail = ui.label("Looking for it...")
            tip = ui.tooltip("RulZ AI Trainer").classes("rz-rail-tip")
        card.on("click", lambda _=None: self.go("settings"))
        self._trainer = (dot, name, detail, tip)
        self._name_trainer_card(card, name.text, detail.text)
        self._trainer_card = card

    @staticmethod
    def _name_trainer_card(card: Any, name: str, detail: str) -> None:
        card.props["aria-label"] = f"{name} {detail}"  # the narrow rail shows only the dot

    async def refresh_trainer(self) -> None:
        if self._trainer is None:
            return
        try:
            dot_cls, name_text, detail_text = await run.io_bound(trainer_status)
        except Exception:  # noqa: BLE001
            log.debug("reading the trainer's state failed", exc_info=True)
            return
        dot, name, detail, tip = self._trainer
        if dot.is_deleted:
            return
        dot.classes(remove="rz-ok-dot")
        if dot_cls:
            dot.classes(add=dot_cls)
        name.set_text(name_text)
        detail.set_text(detail_text)
        tip.set_text(f"{name_text}: {detail_text}")
        self._name_trainer_card(self._trainer_card, name_text, detail_text)

    # ------------------------------------------------------------------ keys

    def _on_key(self, e: Any) -> None:
        if self.state.new and getattr(e.action, "keydown", False) and getattr(e.key, "escape", False):
            for fn in list(self.state.on_escape):
                fn()

    # ------------------------------------------------------------------ Settings: Appearance

    def appearance(self) -> None:
        """Settings, Appearance: light or dark, the page size and the way back to the old look."""
        from ..common import secondary_button
        look = self.state.look
        ui.label("Light or dark").classes("text-base font-semibold")
        theme = ui.toggle({False: "Dark", True: "Light"}, value=bool(look and look.light),
                          on_change=lambda e: look.set(bool(e.value)) if look and bool(e.value) != look.light
                          else None).props("no-caps unelevated").classes("rz-theme-toggle")
        if look is not None:  # the rail's sun / moon button switches it too

            def follow(light: bool) -> None:
                if theme.is_deleted:
                    look.off(follow)
                elif theme.value != light:
                    theme.set_value(light)

            look.on_change(follow)
        ui.label("Page size").classes("text-base font-semibold mt-2")
        ui.label("Makes everything on the page larger or smaller. Kept for this browser.").classes("text-sm rulz-muted")
        with ui.element("div").classes("rz-zoom-row"):
            self._zoom_slider = ui.slider(min=style.ZOOM_MIN, max=style.ZOOM_MAX, step=style.ZOOM_STEP,
                                          value=style.ZOOM_DEFAULT).props('label markers snap aria-label="Page size"')
            self._zoom_label = ui.label(f"{style.ZOOM_DEFAULT}%").classes("rz-zoom-value")
            self._zoom_slider.on("change", lambda e: self.set_zoom(e.args))
            secondary_button("Reset", on_click=lambda: self.set_zoom(style.ZOOM_DEFAULT))
        ui.timer(0.3, self._load_zoom, once=True)
        ui.label("The look").classes("text-base font-semibold mt-2")
        ui.label("This is the new look, a preview. You can go back at any time; nothing on the page is lost.") \
            .classes("text-sm rulz-muted")
        secondary_button("Back to the old UI", on_click=lambda: self.switch_look(False)).classes("self-start")

    async def _load_zoom(self) -> None:
        try:
            size = await ui.run_javascript("window.rzGetZoom ? window.rzGetZoom() : null", timeout=3.0)
        except Exception:  # noqa: BLE001
            return  # no browser (tests) or it went away: the slider stays at 90%
        self._show_zoom(size)

    def _show_zoom(self, size: Any) -> None:
        try:
            size = int(size)
        except (TypeError, ValueError):
            return
        if self._zoom_slider is not None:
            self._zoom_slider.set_value(size)
        if self._zoom_label is not None:
            self._zoom_label.set_text(f"{size}%")

    def set_zoom(self, size: Any) -> int | None:
        size = clamp_zoom(size)
        if size is None:
            return None
        self._show_zoom(size)
        ui.run_javascript(f"window.rzSetZoom && window.rzSetZoom({size})")
        return size


def clamp_zoom(size: Any) -> int | None:
    """A page size in 5% steps between 75% and 110%; None for something that is not a number."""
    if isinstance(size, bool):
        return None
    try:
        size = float(size)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(size):
        return None
    return max(style.ZOOM_MIN, min(style.ZOOM_MAX, int(round(size / style.ZOOM_STEP)) * style.ZOOM_STEP))


def _same(a: str, b: str) -> bool:
    try:
        return Path(a).resolve() == Path(b).resolve()
    except OSError:
        return a == b


# ---------------------------------------------------------------------------------------------------------------------
# For the pages: a header, view tabs, an empty state
# ---------------------------------------------------------------------------------------------------------------------

def head(title: str, sub: str = "") -> tuple[Any, Any, Any]:
    """A page header: the title, a line under it, a box at the right for the page's actions. Returns (the title, the
    line, the actions box)."""
    with ui.element("div").classes("rz-page-head"):
        with ui.element("div").classes("rz-head-left"):
            title_el = ui.label(title).classes("rz-h1").props('role=heading aria-level=1 tabindex=-1')
            sub_label = ui.label(sub).classes("rz-page-sub")
        sub_label.set_visibility(bool(sub))
        actions = ui.element("div").classes("rz-head-actions")
    return title_el, sub_label, actions


def set_line(label: Any, text: str) -> None:
    if label is None or label.is_deleted:
        return
    label.set_text(text)
    label.set_visibility(bool(text))


def view_tabs(tabs: list[tuple[str, str]], current: str, on_change: Callable[[str], Any], label: str) -> dict[str, Any]:
    """The guide's view tabs: [(key, name)]. Returns {key: its button}; `select(key)` is under the key "_select"."""
    buttons: dict[str, Any] = {}

    def select(key: str) -> None:
        for k, b in buttons.items():
            on = k == key
            b.classes(add="rz-current") if on else b.classes(remove="rz-current")
            b.props(f'aria-pressed={"true" if on else "false"}')
        on_change(key)

    with ui.element("div").classes("rz-view-tabs").props(f'role=group aria-label="{label}"'):
        for key, name in tabs:
            with ui.element("button").classes("rz-view-tab").props("type=button") as b:
                ui.label(name)
            b.on("click", lambda _=None, k=key: select(k))
            buttons[key] = b
    for k, b in buttons.items():
        on = k == current
        if on:
            b.classes(add="rz-current")
        b.props(f'aria-pressed={"true" if on else "false"}')
    return {**buttons, "_select": select}


def empty_state(icon: str, title: str, text: str) -> Any:
    with ui.element("div").classes("rz-empty w-full") as box:
        ui.html(svg(icon, 32), sanitize=False)
        ui.label(title).classes("text-lg font-semibold").props("role=heading aria-level=2")
        ui.label(text).classes("text-sm rulz-muted")
    return box
