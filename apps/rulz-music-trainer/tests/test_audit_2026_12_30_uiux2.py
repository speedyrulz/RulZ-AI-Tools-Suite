"""UI/UX audit 2026-12-30 (rendered screens): keys behind a dialog, questions before losing work, the reason Start is
greyed out, names for screen readers, plain wording and the guide's styles."""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import ui  # noqa: E402
from test_webui_queue import Env  # noqa: E402
from test_webui_reuse import anyio_backend, env, one, simulate, wait_until  # noqa: E402, F401

from rulzmusic.webui import pickers, runconfig, theme, vastui, wizard_page  # noqa: E402

WEBUI = Path(theme.__file__).parent
CSS = theme.CSS + theme.EXTRA_CSS

# ---------------------------------------------------------------- the vote keys

KEYS_SCRIPT = """
const sent = [];
let open = true, toggled = 0;
globalThis.document = { querySelector: (q) => (q === '.q-dialog' && open ? {} : null) };
const vm = { voting: true, heard: 0, $emit: (name, v) => sent.push(v), toggle: () => toggled++, hear: () => sent.push('flip') };
const press = (key) => C.methods.onKey.call(vm, { key, target: { tagName: 'BODY' }, preventDefault() {} });
['1', '2', '3', ' ', 'f'].forEach(press);
const behind = { sent: [...sent], toggled };
open = false;
press('1');
console.log(JSON.stringify({ behind, after: sent }));
"""


def test_keys_do_nothing_while_a_dialog_is_open(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("needs Node.js")
    script = tmp_path / "keys.mjs"
    source = (WEBUI / "compare.js").read_text(encoding="utf-8")
    script.write_text(source.replace("export default", "const C =", 1) + KEYS_SCRIPT, encoding="utf-8")
    out = subprocess.run([node, str(script)], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout) == {"behind": {"sent": [], "toggled": 0}, "after": ["first"]}


# ---------------------------------------------------------------- questions before losing work


@pytest.fixture
def queue(tmp_path, monkeypatch):
    monkeypatch.setenv("RULZMUSIC_POWER_DRY_RUN", "1")
    monkeypatch.setenv("RULZMUSIC_APP_DIR", str(tmp_path / "app"))
    monkeypatch.delenv("VAST_INSTANCE", raising=False)
    monkeypatch.delenv("CONTAINER_ID", raising=False)
    return Env(tmp_path)


def labelled_by(user):
    """The text of the label that names the open dialog."""
    dialog = max((d for d in user.find(kind=ui.dialog).elements if d.value), key=lambda d: d.id)
    wanted = dialog._props.get("aria-labelledby")
    return next((e.text for e in dialog.descendants() if isinstance(e, ui.label) and e.html_id == wanted), None)


@pytest.mark.anyio
async def test_removing_a_waiting_run_asks_first(queue):
    queue.q.pause()
    queue.add("one"), queue.add("two")
    async with simulate() as user:
        await user.open("/monitor")
        await user.should_see(marker="queue-remove-one", retries=40)
        assert one(user, "queue-remove-one")._props["aria-label"] == "Remove one from the queue"
        assert one(user, "queue-down-one")._props["aria-label"] == "Move one down"
        user.find(marker="queue-remove-one").click()
        await user.should_see("Remove one from the queue?", retries=30)
        assert labelled_by(user) == "Remove one from the queue?"
        user.find(marker="confirm-cancel").click()
        await user.should_not_see("Remove one from the queue?", retries=30)
        assert list(queue.states()) == ["one", "two"]
        user.find(marker="queue-remove-one").click()
        await user.should_see("Remove one from the queue?", retries=30)
        user.find(marker="confirm-ok").click()
        assert await wait_until(lambda: list(queue.states()) == ["two"])


@pytest.mark.anyio
async def test_leaving_settings_with_unsaved_changes_asks(env):  # noqa: F811
    async with simulate() as user:
        await user.open("/settings")
        await user.should_not_see("Unsaved changes")
        field = next(e for e in user.find(kind=ui.input).elements if e._props.get("label") == "Output folder")
        field.set_value("D:/elsewhere")
        await user.should_see("Unsaved changes", retries=30)
        user.find(kind=ui.button, content="Train").click()
        await user.should_see("Discard your changes?", retries=30)
        user.find(marker="confirm-cancel").click()
        await user.should_not_see("Discard your changes?", retries=30)
        await user.should_see("Output folder")
        user.find(kind=ui.button, content="Train").click()
        await user.should_see("Discard your changes?", retries=30)
        user.find(marker="confirm-ok").click()
        await user.should_see(marker="settings-from", retries=40)  # the Train page


@pytest.mark.anyio
async def test_leaving_settings_without_changes_does_not_ask(env):  # noqa: F811
    async with simulate() as user:
        await user.open("/settings")
        user.find(kind=ui.button, content="Train").click()
        await user.should_see(marker="settings-from", retries=40)


@pytest.mark.anyio
async def test_a_saved_change_is_not_asked_about(env):  # noqa: F811
    async with simulate() as user:
        await user.open("/settings")
        field = next(e for e in user.find(kind=ui.input).elements if e._props.get("label") == "Output folder")
        field.set_value(str(env["app"] / "elsewhere"))
        user.find(kind=ui.button, content="Save").click()
        await user.should_not_see("Unsaved changes", retries=30)
        user.find(kind=ui.button, content="Train").click()
        await user.should_see(marker="settings-from", retries=40)


# ---------------------------------------------------------------- the Train page


@pytest.mark.anyio
async def test_the_reason_start_is_greyed_out_is_next_to_it(env):  # noqa: F811
    env["state"].form.update(dataset=str(env["ds"]), output_root=str(env["out"]), name="")
    async with simulate() as user:
        await user.open("/train")
        line = one(user, "start-blocked")
        assert line.visible and line.text.startswith("Cannot start yet: ")
        errors, _ = runconfig.validate(env["state"].form)
        assert errors[0] in line.text


@pytest.mark.parametrize("key,value,said", [("lr", 0, "Learning rate must be above 0"),
                                            ("lr", "x", "Learning rate must be a number"),
                                            ("grad_accum", 1.5, "Gradient accumulation must be a whole number")])
def test_errors_use_the_field_names(tmp_path, key, value, said):
    form = runconfig.form_defaults(str(tmp_path), str(tmp_path))
    errors, _ = runconfig.validate({**form, "name": "x", key: value})
    assert said in errors


def test_the_wizard_summary_uses_the_field_names():
    text = wizard_page.settings_summary({"rank": 8, "alpha": 16, "lr": 1e-4, "lr_scheduler": "cosine",
                                         "warmup_steps": 5, "steps": 100, "grad_accum": 4, "max_seconds": 30,
                                         "save_every": 25})
    assert "learning rate 0.0001" in text and "gradient accumulation 4" in text and "grad_accum" not in text


def test_the_folder_picker_counts_files():
    assert pickers.audio_line(0) == "No audio files directly in this folder"
    assert pickers.audio_line(1) == "1 audio file in this folder"
    assert pickers.audio_line(2) == "2 audio files in this folder"


# ---------------------------------------------------------------- names for screen readers


@pytest.mark.anyio
async def test_dialogs_and_the_picker_field_have_names(env):  # noqa: F811
    env["state"].form.update(dataset=str(env["ds"]), output_root=str(env["out"]))
    async with simulate() as user:
        await user.open("/train")
        user.find(marker="save-preset").click()
        await user.should_see(marker="preset-name", retries=30)
        assert labelled_by(user) == "Save as preset"
        user.find(kind=ui.button, content="Cancel").click()
        await user.open("/settings")
        user.find(kind=ui.button, content="Browse").elements  # the first folder field
        fire_click(sorted(user.find(kind=ui.button, content="Browse").elements, key=lambda b: b.id)[0])
        await user.should_see("Use this folder", retries=30)
        assert labelled_by(user) == "Choose the output folder"
        assert any(e._props.get("aria-label") == "Folder path" for e in user.find(kind=ui.input).elements)


def fire_click(button):
    found = [x for x in button._event_listeners.values() if x.type == "click"]
    button._handle_event({"listener_id": found[0].id, "args": {}})


def test_every_dialog_and_progress_bar_is_named():
    """Also the vast.ai, fleet and licence dialogs, which the simulation cannot reach without a fake account."""
    unnamed = []
    for path in WEBUI.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        opened = len(re.findall(r"with ui\.dialog\(\)", text))
        if len(re.findall(r"\bnamed\(\w+(\.\w+)?, ", text)) < opened:
            unnamed.append(f"{path.name}: dialog")
        for found in re.finditer(r"ui\.linear_progress\(", text):
            if "aria-label" not in text[found.start():found.start() + 250]:
                unnamed.append(f"{path.name}: progress bar")
    assert unnamed == []


# ---------------------------------------------------------------- the pages


@pytest.mark.anyio
async def test_compare_does_not_open_on_two_identical_renders(env):  # noqa: F811
    from test_webui_compare import make_run, score

    make_run(env["out"], "only-run", [score(0, "p1", 1), score(100, "p1", 1)])
    async with simulate() as user:
        await user.open("/compare")
        await user.should_see(marker="a-step", retries=40)
        assert await wait_until(lambda: one(user, "a-step").value == 100)
        assert one(user, "b-step").value == 0
        await user.should_not_see("Pick two different renders")


@pytest.mark.anyio
async def test_fields_with_a_label_and_a_placeholder_keep_them_apart(env, monkeypatch):  # noqa: F811
    monkeypatch.delenv("VAST_INSTANCE", raising=False)
    monkeypatch.delenv("CONTAINER_ID", raising=False)
    async with simulate() as user:
        for page in ("/fleet", "/monitor", "/tryit", "/train"):
            await user.open(page)
            over = [e._props.get("label") for e in list(user.client.elements.values())  # hidden fields too
                    if isinstance(e, ui.input) and e._props.get("label") and e._props.get("placeholder") and not e._props.get("stack-label")]
            assert over == [], page


# ---------------------------------------------------------------- the guide's styles


def test_a_red_button_gets_darker_on_hover_in_the_dark_look():
    assert "--rz-red-hover: #cd010c;" in CSS.split("body.body--light {")[0]
    assert re.search(r"body\.body--light \{[^}]*--rz-red-hover: #C8000B;", CSS)
    rules = re.findall(r"\.q-btn\.bg-primary:not\(\.q-btn--flat\):not\(\.q-btn--outline\):hover \{ background: ([^;}]*)", CSS)
    assert rules == ["var(--rz-red-hover)", "var(--rz-red-hover) !important"]


def test_capitals_are_only_for_the_wordmark():
    assert (CSS + vastui.VAST_CSS).count("text-transform: uppercase") == 1  # .rz-wordmark
    assert "uppercase" not in (WEBUI / "pickers.py").read_text(encoding="utf-8")
    assert "uppercase" not in (WEBUI / "vastui.py").read_text(encoding="utf-8")


def test_field_hints_and_the_song_table():
    assert ".q-field:not(.q-field--error) .q-field__bottom { color: var(--rz-muted); }" in CSS  # errors stay red
    assert "@media (max-width: 959px)" in CSS and "minmax(0, 3fr)" in CSS


@pytest.mark.anyio
async def test_the_coming_later_goals_keep_readable_text(env):  # noqa: F811
    async with simulate() as user:
        await user.open("/wizard")
        note = next(iter(user.find(content="Coming later.").elements))
        box = note.parent_slot.parent
        assert "opacity" not in box._style


@pytest.mark.anyio
async def test_the_logo_and_the_readme_link_still_open_a_new_tab_with_ctrl(env):  # noqa: F811
    async with simulate() as user:
        await user.open("/settings")
        links = [e for e in user.find(kind=ui.link).elements if e.props["href"] in ("/", "/readme")]
        assert len(links) == 2
        for link in links:
            [listener] = [e for e in link._event_listeners.values() if e.type.startswith("click")]
            assert "exact" in listener.to_dict()["modifiers"]  # Ctrl, Shift and the middle button stay the browser's
