"""UI/UX audit 2026-12-27: focus ring, readable messages, named icon buttons, and the dialogs and pickers that needed a
mouse or named the wrong button."""
import ast
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import ui  # noqa: E402
from test_webui_reuse import anyio_backend, env, one, simulate, wait_until  # noqa: E402, F401

from rulzmusic import notify  # noqa: E402
from rulzmusic.webui import formstore, pickers, theme  # noqa: E402
from rulzmusic.webui import vastui as v  # noqa: E402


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
    assert "@media (max-width: 1199px) { .rz-wordmark { display: none; } }" in theme.CSS


def unnamed(user):
    """The icon-only buttons on the page without an accessible name."""
    return [b._props.get("icon") for b in user.find(kind=ui.button).elements
            if b._props.get("icon") and not b.text and not b._props.get("aria-label")]


def test_every_icon_only_button_in_the_code_has_a_name():
    """Also the pages and rows the simulation does not draw. Left out: the Rent button gets its text when the dialog is drawn."""
    known, found, seen = {("vastui.py", "shopping_cart_checkout")}, [], 0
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
@pytest.mark.parametrize("page", ["/train", "/tryit", "/settings"])
async def test_icon_buttons_have_a_name(env, page):  # noqa: F811
    async with simulate() as user:
        await user.open(page)
        if page == "/tryit":
            user.find(kind=ui.button, content="Add a prompt").click()
            await user.should_see("Remove this prompt", retries=20)
        assert unnamed(user) == []


@pytest.mark.anyio
async def test_the_folder_picker_names_its_icon_buttons(env):  # noqa: F811
    async with simulate() as user:
        await user.open("/settings")
        with user:
            ui.timer(0, lambda: pickers.pick_folder("Choose"), once=True)
        await user.should_see("Use this folder", retries=30)
        assert unnamed(user) == []


def test_the_favourite_star_is_named():
    assert ":aria-label=\"props.row.favorite ? 'Remove favorite' : 'Favorite'\"" in v.RENT_SLOT


@pytest.mark.anyio
async def test_a_preset_needs_a_name_and_enter_saves_it(env):  # noqa: F811
    async with simulate() as user:
        await user.open("/train")
        user.find(marker="save-preset").click()
        await user.should_see("Preset name")
        field = one(user, "preset-name")
        assert "autofocus" in field._props
        user.find(marker="preset-save").click()
        assert await wait_until(lambda: field.error == "Enter a name.", 2)
        assert formstore.presets() == {}
        field.set_value(" mine ")
        assert not field.error
        fire(field, "keydown.enter")
        assert await wait_until(lambda: "mine" in formstore.presets(), 5)


@pytest.mark.anyio
async def test_the_main_button_of_the_preset_dialog_is_last(env):  # noqa: F811
    async with simulate() as user:
        await user.open("/train")
        user.find(marker="save-preset").click()
        await user.should_see("Preset name")
        row = one(user, "preset-save").parent_slot.children
        assert [b.text for b in row] == ["Cancel", "Save"]


@pytest.mark.anyio
async def test_the_main_button_of_the_yue2_dialog_is_last(env):  # noqa: F811
    env["state"].form.update(dataset=str(env["ds"]), family="yue2", variant="3b", license_accepted=False)
    async with simulate() as user:
        await user.open("/train")
        user.find(marker="license-gate-accept").click()
        await user.should_see("YuE2 is non-commercial", retries=30)
        row = one(user, "yue2-accept").parent_slot.children
        assert [b.text for b in row] == ["Cancel", "I understand"]


@pytest.mark.anyio
async def test_the_publish_question_has_a_title_and_upload_is_last(env, monkeypatch):  # noqa: F811
    async with simulate() as user:
        page = sys.modules["rulzmusic.webui.tryit_page"]  # the simulation imports the pages again
        monkeypatch.setattr(page, "publish_runs",
                            lambda root: [{"path": "run-a", "name": "run-a", "loras": ["a.safetensors"]}])
        monkeypatch.setattr(page, "publish_preview", lambda *args: {"files": ["a.safetensors"], "card": "---\n---\nx"})
        await user.open("/tryit")
        assert await wait_until(lambda: one(user, "publish-lora").value == "a.safetensors")
        user.find(marker="publish-go").click()
        await user.should_see("Upload to Hugging Face?", retries=30)
        row = one(user, "publish-confirm").parent_slot.children
        assert [b.text for b in row] == ["Cancel", "Upload"]


@pytest.mark.anyio
async def test_removing_a_channel_names_the_button_that_saves_it(env):  # noqa: F811
    notify.save(env["app"] / ".webui_notify.json", {"channels": [notify.new_channel()]})
    async with simulate() as user:
        await user.open("/settings")
        user.find(kind=ui.button, content="Remove").click()
        await user.should_see("after you press Update channels.", retries=30)
        await user.should_see(kind=ui.button, content="Update channels")


@pytest.mark.anyio
@pytest.mark.parametrize("key", ["keydown.enter", "keydown.space.prevent"])
async def test_an_instance_is_chosen_with_the_keyboard(env, monkeypatch, key):  # noqa: F811
    monkeypatch.delenv("VAST_INSTANCE", raising=False)
    monkeypatch.delenv("CONTAINER_ID", raising=False)

    class Manager:
        def preview(self, config, root, gpus=1):
            return SimpleNamespace(files=[], blockers=[], changes=[],
                                   datasets=[{"name": "ds", "files": 1, "bytes": 1000}])

        def instances(self):
            base = {"status": "running", "gpu_name": "RTX 4090", "num_gpus": 1, "dph_total": 0.45, "is_rulz": True,
                    "ours": True, "install": False, "sends": []}
            return [{**base, "id": 77, "selectable": True}, {**base, "id": 78, "selectable": False, "reason": "Busy"}]

        def sends(self):
            return []

    class Market:
        def prefs(self):
            return {}

    for name in ("market", "manager", "key_override"):
        monkeypatch.setattr(v.SERVICES, name, getattr(v.SERVICES, name))
    env["state"].form.update(dataset=str(env["ds"]), name="send")
    v.SERVICES.install(market=Market(), manager=Manager(), has_key=True)
    async with simulate() as user:
        await user.open("/train")
        user.find(marker="run-on-vast").click()
        await user.should_see("Send to vast.ai", retries=30)
        user.find(kind=ui.button, content="Send to vast.ai").click()
        await user.should_see(marker="vast-instance-77", retries=40)
        row, busy = one(user, "vast-instance-77"), one(user, "vast-instance-78")
        assert (row._props["role"], row._props["tabindex"], row._props["aria-checked"]) == ("radio", "0", "false")
        assert row.parent_slot.parent._props["role"] == "radiogroup"
        assert busy._props["aria-disabled"] == "true" and "tabindex" not in busy._props
        focused = []
        monkeypatch.setattr(type(row), "run_method", lambda self, name, *args, **kw: focused.append((self, name)))
        fire(row, key)
        assert await wait_until(lambda: one(user, "vast-instance-77")._props["aria-checked"] == "true", 5)
        assert focused == [(one(user, "vast-instance-77"), "focus")]  # the list was drawn again: the focus stays on the row
