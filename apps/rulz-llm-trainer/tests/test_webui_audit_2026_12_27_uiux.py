# Named test_webui_*: NiceGUI's user_simulation drops the rulzllm package from sys.modules on exit (see test_webui_audit.py).
"""UI/UX audit 2026-12-27: focus ring, readable messages, named icon buttons, the preset dialog from the keyboard, and the
reason a run cannot be continued."""
import ast
import json
import re
from pathlib import Path

import pytest

pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import ui  # noqa: E402
from test_webui_start import anyio_backend, app, make_parent, one, simulate  # noqa: E402, F401

from rulzllm.runlock import RunLock  # noqa: E402
from rulzllm.webui import pickers, presets, theme  # noqa: E402


def theme_layer():
    """The part of the stylesheet in the first cascade layer, the only place that beats Quasar's !important rules."""
    css = theme.CSS + theme.EXTRA_CSS
    return css[css.index("@layer theme {"):css.index("\n}\n", css.index("@layer theme {"))]


def test_the_focus_ring_beats_quasars_no_outline():
    layer = theme_layer()
    ring = re.search(r"([^{}]*\.q-btn:focus-visible[^{}]*)\{([^}]*)\}", layer)
    assert ring and all(f".{c}:focus-visible" in ring[1] for c in ("q-btn", "q-checkbox", "q-toggle", "q-radio"))
    assert "outline: 2px solid var(--rz-red) !important" in ring[2]
    white = re.search(r"\.q-btn\.bg-primary[^{}]*:focus-visible\s*\{([^}]*)\}", layer)
    assert "outline: 2px solid #fff !important" in white[1] and "outline-offset: -4px !important" in white[1]


def test_message_text_is_readable_and_labelled_selects_fit_their_box():
    css = theme.CSS + theme.EXTRA_CSS
    # Quasar's text-white is !important too: only the first layer beats it
    assert ".q-notification.bg-positive, .q-notification.bg-negative { color: #111114 !important; }" in theme_layer()

    def light(color):
        parts = [int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        r, g, b = (c / 12.92 if c <= .03928 else ((c + .055) / 1.055) ** 2.4 for c in parts)
        return .2126 * r + .7152 * g + .0722 * b

    for fill in ("#4ade80", "#ff5a5f"):  # theme.setup's positive and negative
        assert (light(fill) + .05) / (light("#111114") + .05) >= 4.5
    assert ".q-select.q-field--labeled .q-field__native { min-height: 20px; }" in css


def test_the_wordmark_leaves_a_narrow_top_bar():
    assert "@media (max-width: 899px) { .rz-wordmark { display: none; } }" in theme.CSS


def unnamed(user):
    """The icon-only buttons on the page without an accessible name."""
    return [b._props.get("icon") for b in user.find(kind=ui.button).elements
            if b._props.get("icon") and not b.text and not b._props.get("aria-label")]


def test_every_icon_only_button_in_the_code_has_a_name():
    """Also the pages and rows the simulation does not draw. Left out: queue_view's helper sets aria-label through _props."""
    known, found, seen = {("queue_view.py", None)}, [], 0
    for path in Path(theme.__file__).parent.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        parent = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or ast.unparse(node.func) not in ("ui.button", "button"):
                continue
            icon = next((k.value for k in node.keywords if k.arg == "icon"), None)
            if icon is None or (node.args and getattr(node.args[0], "value", True) != ""):
                continue
            seen += 1
            chain = node  # the calls after it: .props(...).classes(...)
            while isinstance(parent[chain], ast.Attribute) or getattr(parent[chain], "func", None) is chain:
                chain = parent[chain]
            if "aria-label" not in ast.unparse(chain) and (path.name, getattr(icon, "value", None)) not in known:
                found.append(f"{path.name}:{node.lineno}")
    assert seen > 5 and found == []


def fire(element, event):
    """Send an element's own event, as the browser does (a key press on it)."""
    found = [x for x in element._event_listeners.values() if x.type == event]
    assert found, f"nothing listens to {event}"
    element._handle_event({"listener_id": found[0].id, "args": {}})


@pytest.mark.anyio
@pytest.mark.parametrize("page", ["/data", "/train", "/monitor", "/settings"])
async def test_icon_buttons_have_a_name(app, page):  # noqa: F811
    async with simulate() as user:
        await user.open(page)
        assert unnamed(user) == []


@pytest.mark.anyio
async def test_the_folder_picker_names_its_icon_buttons(app):  # noqa: F811
    async with simulate() as user:
        await user.open("/settings")
        with user:
            ui.timer(0, lambda: pickers.pick_folder("Choose"), once=True)
        await user.should_see("Use this folder", retries=30)
        assert unnamed(user) == []


@pytest.mark.anyio
async def test_enter_saves_the_preset(app):  # noqa: F811
    async with simulate() as user:
        await user.open("/train")
        user.find(marker="preset-save-as").click()
        await user.should_see("Save as a preset")
        field = one(user, "preset-name")
        assert "autofocus" in field._props
        field.set_value("mine")
        fire(field, "keydown.enter")
        await user.should_see("Saved the preset mine.", retries=30)
        assert "mine" in presets.list_presets()


@pytest.mark.anyio
@pytest.mark.parametrize("steps", [(), (50,)])
async def test_a_run_that_cannot_be_continued_says_why(app, steps):  # noqa: F811
    parent = make_parent(app.output_root(), steps=steps)
    (parent / "status.json").write_text(json.dumps({"state": "failed", "step": 3, "steps": 100}), encoding="utf-8")
    app.monitor_job = str(parent)
    async with simulate() as user:
        await user.open("/monitor")
        assert one(user, "continue-shown-run").enabled is bool(steps)
        text = "This run has no complete checkpoint to continue from."
        await (user.should_not_see if steps else user.should_see)(text)
        tip = next(t for t in user.client.elements.values() if isinstance(t, ui.tooltip)
                   and t.text == "No complete checkpoint to continue from")
        assert ("no-parent-event" in tip._props) is bool(steps)


@pytest.mark.anyio
async def test_a_run_before_its_first_checkpoint_says_yet(app):  # noqa: F811
    parent = make_parent(app.output_root(), steps=())
    (parent / "status.json").write_text(json.dumps({"state": "training", "step": 3, "steps": 100}), encoding="utf-8")
    app.monitor_job = str(parent)
    with RunLock(parent):  # a trainer works on it
        async with simulate() as user:
            await user.open("/monitor")
            await user.should_see("This run has no complete checkpoint to continue from yet.")
