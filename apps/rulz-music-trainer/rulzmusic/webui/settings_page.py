"""Settings: look, default folders, Hugging Face cache, host and port (read-only), the model licence line."""
from __future__ import annotations

from nicegui import run, ui

from .. import notify
from . import settings as settings_mod
from . import state
from .frame import confirm, frame, notify_error, notify_ok, request_is_local
from .theme import button, set_unsaved
from .widgets import card, folder_input, page_title

LICENCE_LINE = "ACE-Step 1.5: model weights MIT; model code Apache-2.0."

# MT 0.11: the Notifications card
NOTIFY_FILE = ".webui_notify.json"  # its own file, never .webui_settings.json
REMOTE_NOTE = "Notifications can be changed only from a browser on this computer."
ELLIPSIS = chr(0x2026)
NOTIFY_HELP = ("ntfy is a free push-notification service (ntfy.sh). Install its app, choose a topic name nobody would "
               "guess, and paste the topic URL here. Keep that URL private: anyone who knows it can read your messages.")
NOTIFY_PRIVACY = "Messages hold run names, steps and instance numbers, never folder paths or pictures."


def notify_path():
    return settings_mod.app_dir() / NOTIFY_FILE


def mask_url(url) -> str:
    """What the URL field shows for a saved URL: an ellipsis and its last 4 characters (nothing else of the secret)."""
    url = str(url or "").strip()
    if not url:
        return ""
    return ELLIPSIS + url[-4:] if len(url) > 8 else ELLIPSIS


def resolve_url(typed, saved) -> str:
    """The URL a field means: the saved one when the field still shows its mask, else what was typed (empty clears)."""
    typed, saved = str(typed or "").strip(), str(saved or "").strip()
    if saved and typed == mask_url(saved):
        return saved
    return typed


def build_settings(rows) -> tuple[dict | None, list[str]]:
    """The settings dict to save from the form's rows ({id, kind, url (as shown), saved_url, enabled, events}), and
    the problems that stop it (then the dict is None)."""
    channels, problems = [], []
    for i, row in enumerate(rows, 1):
        kind = row.get("kind") if row.get("kind") in notify.CHANNEL_KINDS else "ntfy"
        url = resolve_url(row.get("url"), row.get("saved_url"))
        label = f"Channel {i} ({notify.CHANNEL_KINDS[kind]})"
        problem = notify.url_problem(url)
        if problem:
            problems.append(f"{label}: {problem}")
        elif row.get("enabled") and not url:
            problems.append(f"{label}: enter its URL, or turn it off.")
        events = [k for k in notify.EVENT_LABELS if k in (row.get("events") or ())]
        channels.append({"id": str(row.get("id") or ""), "kind": kind, "url": url, "enabled": bool(row.get("enabled")),
                         "events": events})
    return (None if problems else {"channels": channels}), problems


def save_notifications(rows, local: bool, path=None) -> tuple[bool, str]:
    """The Save button: (ok, one sentence). A remote viewer changes nothing."""
    if not local:
        return False, REMOTE_NOTE
    data, problems = build_settings(rows)
    if data is None:
        return False, " ".join(problems)
    try:
        notify.save(path or notify_path(), data)
    except ValueError as e:
        return False, str(e)
    except OSError as e:
        return False, f"Could not save the notification settings: {e.strerror or type(e).__name__}."
    return True, "Notification settings saved."


def send_channel_test(row, local: bool, notifier=None) -> tuple[bool, str]:
    """The Send a test button for one row (as the form shows it, saved or not): (ok, one sentence). Blocks."""
    if not local:
        return False, REMOTE_NOTE
    if not resolve_url(row.get("url"), row.get("saved_url")):
        return False, "Enter the channel's URL first."
    data, problems = build_settings([{**row, "enabled": True}])
    if data is None:
        return False, " ".join(problems)
    channel = data["channels"][0]
    ok, err = (notifier or notify.Notifier(notify_path(), threaded=False)).send_test(channel)
    return (True, "Test message sent.") if ok else (False, f"The test message was not sent. {err}")


def _notifications_card(changed):
    """Draws the card and returns a test of whether it holds changes that are not saved. `changed` is called after
    every edit, added or removed channel and save."""
    if not request_is_local():
        with card("Notifications", "notifications"):
            ui.label(REMOTE_NOTE).classes("text-sm")
        return lambda: False
    rows: list[dict] = []
    with card("Notifications", "notifications"):
        ui.label(NOTIFY_HELP).classes("rz-hint")
        ui.label(NOTIFY_PRIVACY).classes("rz-hint")
        box = ui.column().classes("w-full gap-3")

        def form_values(row: dict) -> dict:
            return {"id": row["id"], "kind": row["kind"].value, "url": row["url"].value, "saved_url": row["saved_url"],
                    "enabled": bool(row["enabled"].value),
                    "events": [k for k, cb in row["events"].items() if cb.value]}

        async def on_test(row: dict) -> None:
            local = request_is_local()
            ok, msg = await run.io_bound(send_channel_test, form_values(row), local)
            (notify_ok if ok else notify_error)(msg)

        async def on_remove(row: dict) -> None:
            if not request_is_local():
                notify_error(REMOTE_NOTE)
                return
            if await confirm("Remove this channel?", "It is removed from this list now and is gone from the saved "
                             "settings after you press Update channels.", ok_label="Remove", primary=False):
                rows.remove(row)
                row["holder"].delete()
                changed()

        def on_save() -> None:
            ok, msg = save_notifications([form_values(r) for r in rows], request_is_local())
            if not ok:
                notify_error(msg)
                return
            kept.clear()
            saved = {c["id"]: c["url"] for c in notify.load(notify_path())["channels"]}
            for r in rows:  # show the masks again
                r["saved_url"] = saved.get(r["id"], "")
                r["url"].value = mask_url(r["saved_url"])
            kept.extend(form_values(r) for r in rows)
            changed()
            notify_ok(msg)

        def add(channel: dict) -> None:
            row: dict = {"id": channel["id"], "saved_url": channel["url"], "events": {}}
            with box:
                with card(classes="gap-2") as holder:
                    row["holder"] = holder
                    with ui.row().classes("w-full items-center gap-3"):
                        row["kind"] = ui.select(notify.CHANNEL_KINDS, value=channel["kind"], label="Type") \
                            .props("outlined dense").classes("w-56")
                        row["url"] = ui.input("URL", value=mask_url(channel["url"]), password=True,
                                              password_toggle_button=False, placeholder="https://...") \
                            .props("outlined dense stack-label autocomplete=off").classes("w-96 max-w-full")
                        row["enabled"] = ui.switch("Enabled", value=channel["enabled"])
                    for group, kinds in notify.GROUPS.items():
                        ui.label(group).classes("text-sm font-semibold")
                        with ui.row().classes("w-full gap-x-4 gap-y-0"):
                            for key in kinds:
                                row["events"][key] = ui.checkbox(notify.EVENT_LABELS[key],
                                                                 value=key in channel["events"])
                    with ui.row().classes("w-full gap-2"):
                        button("Send a test", icon="send", on_click=lambda r=row: on_test(r))
                        button("Remove", icon="delete", kind="ghost", on_click=lambda r=row: on_remove(r))
            rows.append(row)
            for field in (row["kind"], row["url"], row["enabled"], *row["events"].values()):
                field.on_value_change(lambda: changed())

        def on_add() -> None:
            if not request_is_local():
                notify_error(REMOTE_NOTE)
                return
            add(notify.new_channel())
            changed()

        for channel in notify.load(notify_path())["channels"]:
            add(channel)
        kept = [form_values(r) for r in rows]  # as saved
        with ui.row().classes("w-full gap-2"):
            button("Add channel", icon="add", on_click=on_add)
            button("Update channels", icon="save", on_click=on_save)
    return lambda: [form_values(r) for r in rows] != kept


def readme_path():
    return settings_mod.package_root() / "README.md"


def build() -> None:
    st = state.get()
    cfg = st.settings
    with frame("settings") as look:
        page_title("Settings", f"Saved in {settings_mod.app_dir() / settings_mod.SETTINGS_FILE}.")

        with card("Look", "contrast"):
            toggle = ui.toggle({"dark": "Dark", "light": "Light"}, value="light" if look.light else "dark") \
                .props("no-caps unelevated")
            toggle.on_value_change(lambda e: look.set(e.value == "light"))
            look.on_change(lambda light: toggle.set_value("light" if light else "dark"))

        with card("Folders", "folder"):
            output = folder_input("Output folder", cfg.output_dir, title="Choose the output folder",
                                  hint=f"Empty: {settings_mod.app_dir() / 'output'}")
            dataset_dir = folder_input("Default dataset folder", cfg.dataset_dir, title="Choose the default dataset folder")
            hf_cache = folder_input("Hugging Face cache folder", cfg.hf_cache_dir, title="Choose the Hugging Face cache folder",
                                    hint="Empty: Hugging Face's default.")

        with card("This server", "dns"):
            ui.input("Host", value=st.host).props("outlined dense readonly").classes("w-64")
            ui.input("Port", value=str(st.port)).props("outlined dense readonly").classes("w-64")
            ui.label("Set with --host and --port when starting the WebUI.").classes("rz-hint")

        channels_changed = _notifications_card(lambda: paint_unsaved())

        with card("Model licence", "gavel"):
            ui.label(LICENCE_LINE).classes("text-sm")
            readme = ui.link("Open the README", "/readme").classes("rz-link text-sm")

        def typed() -> list[str]:
            return [(f.value or "").strip() for f in (output, dataset_dir, hf_cache)]

        kept = typed()  # as saved

        def paint_unsaved() -> None:
            unsaved.set_visibility(typed() != kept)  # beside Save, which writes the folders only
            set_unsaved(typed() != kept or channels_changed())

        async def leave() -> bool:
            if typed() == kept and not channels_changed():
                return True
            discard = await confirm("Discard your changes?", "The changes on this page are not saved.",
                                    ok_label="Discard", cancel_label="Keep editing", primary=False)
            if discard:
                set_unsaved(False)  # asked once: the browser does not ask again
            return discard

        def save() -> None:
            # Only the three folder fields are written, onto the file as it is now: this page was built earlier, and
            # another tab may have changed other fields since (the accepted model licence, the look).
            before = str(st.settings.effective_output_dir())
            try:
                saved = settings_mod.update(output_dir=(output.value or "").strip(),
                                            dataset_dir=(dataset_dir.value or "").strip(),
                                            hf_cache_dir=(hf_cache.value or "").strip())
            except OSError as e:
                notify_error(f"Could not save the settings: {e}")
                return
            now = str(saved.effective_output_dir())
            if now != before:  # also back to the default when cleared; else the Train page keeps a folder of its own
                st.form["output_root"] = now
            st.dataset_dir = saved.dataset_dir or st.dataset_dir
            kept[:] = typed()
            paint_unsaved()
            notify_ok("Settings saved.")

        with ui.row().classes("items-center gap-3"):
            button("Save", icon="save", kind="primary", on_click=save)
            with ui.row().classes("rz-status warn items-center gap-1 no-wrap") as unsaved:
                ui.icon("edit").classes("text-base")
                ui.label("Unsaved changes")
        for field in (output, dataset_dir, hf_cache):
            field.on_value_change(paint_unsaved)
        paint_unsaved()
        look.leave = leave
        ui.context.client.on_connect(paint_unsaved)  # again after a lost connection
        readme.on("click.exact.prevent", lambda: look.go("/readme"))


# Quasar shows a <summary> as a plain block: without its arrow a fold-out box looks like ordinary text.
README_CSS = """
.rz-readme summary { display: list-item; list-style: disclosure-closed inside; cursor: pointer; font-weight: 600; }
.rz-readme details[open] > summary { list-style-type: disclosure-open; }
.rz-readme details { margin: 8px 0; }
"""


def build_readme() -> None:
    with frame("settings"):
        try:
            text = readme_path().read_text(encoding="utf-8")
        except OSError:
            text = "The README was not found."
        with ui.card().classes("rulz-card w-full p-5").props("flat"):
            ui.add_css(README_CSS)
            # header-ids: the README links to its own sections
            ui.markdown(text, extras=["fenced-code-blocks", "tables", "header-ids"]).classes("rz-readme")
