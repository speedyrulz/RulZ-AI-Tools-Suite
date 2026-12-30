"""Ask AI tab: send the knowledge, dataset, recommendation and run analysis to an AI CLI (read-only) and show the
answer, with the command that ran, how long it took and a clear error when it failed."""

from __future__ import annotations

from typing import Any

from nicegui import ui

from .. import advisor, settings
from . import common
from .common import AppState


def build(state: AppState) -> None:
    knowledge, kerr = common.get_knowledge()
    cfg = settings.get()
    found = advisor.available()
    head: dict[str, Any] = {}

    def build_head() -> None:
        from .new.frame import head as page_head
        _title, head["line"], _actions = page_head("Ask AI", "")
        show_head()

    def show_head() -> None:
        from .new.frame import set_line
        if "provider" not in head:
            return
        p = head["provider"].value
        if p in advisor.PROVIDERS:
            model = (head["model"].value or "").strip()
            text = advisor.PROVIDER_LABELS[p] + (f" · {model}" if model else "") \
                + ("" if found.get(p) else " · not installed")
        else:
            text = "No provider chosen"
        set_line(head.get("line"), text + " · runs read-only in an empty temporary folder")

    common.new_part(state, build_head)

    with common.section("Ask an AI", "psychology",
                        "Sends the knowledge for your model and your own results to a coding assistant on this PC. "
                        "It runs read-only in an empty temporary folder and never touches your files. Folder paths "
                        "are left out, and <trigger> replaces your trigger word and dataset folder names. Your "
                        "question is sent as you type it."):
        with ui.row().classes("items-center gap-3 w-full"):
            # Settings > Default provider "None" means: no provider is preselected, the user picks one
            default = cfg.advisor if cfg.advisor in advisor.PROVIDERS else (None if cfg.advisor == "none" else "claude")
            provider = ui.select({p: advisor.PROVIDER_LABELS[p] + ("" if found[p] else " (not installed)")
                                  for p in advisor.PROVIDERS}, value=default, label="Provider") \
                .props("outlined dense").classes("w-64")
            model_in = ui.input(label="Model (optional)", value=cfg.model_for(default)) \
                .props("outlined dense clearable").classes("w-60")
            ui.label("").classes("flex-grow")
        filled = {"provider": default, "model": cfg.model_for(default)}  # what the settings put in the two fields

        def fill_model(name: str | None) -> None:
            filled["model"] = settings.get().model_for(name)
            model_in.set_value(filled["model"])

        def settings_saved() -> None:
            """Saved settings show here at once, but not over what the user picked or typed on this tab."""
            advisor_name = settings.get().advisor
            wanted = advisor_name if advisor_name in advisor.PROVIDERS else None
            if (model_in.value or "") != filled["model"]:
                return  # a typed model name belongs to the provider picked with it
            if provider.value == filled["provider"]:
                filled["provider"] = wanted
                provider.set_value(wanted)
            fill_model(provider.value)

        provider.on_value_change(lambda e: fill_model(e.value))
        state.on_settings_saved.append(settings_saved)
        head.update(provider=provider, model=model_in)
        provider.on_value_change(lambda _: show_head())
        model_in.on_value_change(lambda _: show_head())
        show_head()
        status = ui.label("").classes("text-xs rulz-muted")

        def show_status() -> None:
            if provider.value not in advisor.PROVIDERS:
                status.set_text("No provider chosen: pick one above (Settings sets the one that starts selected).")
                return
            path = found.get(provider.value)
            status.set_text(f"{advisor.PROVIDER_LABELS[provider.value]}: {path}" if path else
                            f"{advisor.PROVIDER_LABELS[provider.value]} was not found on PATH. "
                            f"{advisor.SETUP_HINT[provider.value]}")

        provider.on_value_change(lambda _: show_status())
        show_status()

        include_scan = ui.checkbox("Include the dataset summary", value=True)
        include_rec = ui.checkbox("Include the recommendation", value=True)
        include_run = ui.checkbox("Include the run analysis", value=True)

        question = ui.textarea(label="Your question", placeholder="Type a question or pick one below.") \
            .props("outlined autogrow stack-label").classes("w-full")
        ui.label("Questions to start from:").classes("text-xs rulz-muted")
        with ui.row().classes("gap-2 flex-wrap"):
            for q in advisor.PRESET_QUESTIONS:
                common.secondary_button(q, on_click=lambda q=q: question.set_value(q), small=True)

        with ui.expansion("Context that will be sent", icon="description").classes("w-full") as preview_exp:
            preview = ui.label("").classes("rz-pre rz-box p-3 w-full").style("max-height: 420px; overflow: auto")

        def make_context() -> str:
            mid = state.model_id or ""
            if state.run is not None and include_run.value and knowledge is not None \
                    and (state.focus == "run" or not mid or not (include_rec.value and state.rec)):
                run_model = state.run.arch or state.run.config.get("model_arch")
                mid = run_model if run_model in knowledge.models else mid
            return advisor.build_context(
                knowledge, mid,
                scan=state.scan if include_scan.value else None,
                rec=state.rec if include_rec.value else None,
                run=state.run if include_run.value else None,
                findings=state.findings if include_run.value else None,
                proposals=state.proposals if include_run.value else None,
                question=question.value or "")

        def refresh_preview() -> None:
            if not preview_exp.value:  # 22-52 KB: only built while somebody looks at it, never on a keystroke
                return
            if knowledge is None:
                preview.set_text(f"{kerr}\n\n(Without the knowledge base only your own results are sent.)")
                return
            preview.set_text(make_context())

        for el in (include_scan, include_rec, include_run):
            el.on_value_change(lambda _: refresh_preview())
        question.on_value_change(lambda _: refresh_preview())
        preview_exp.on_value_change(lambda e: refresh_preview() if e.value else None)
        state.on_context_change.append(refresh_preview)
        refresh_preview()

        with ui.row().classes("items-center gap-3"):
            ask_btn = common.primary_button("Ask", "send")
            spinner = ui.spinner(size="sm")
            spinner.set_visibility(False)
            timer_label = ui.label("").classes("text-xs rulz-muted").props("role=status")
        answer_box = ui.column().classes("w-full gap-2")

        async def do_ask() -> None:
            if not (question.value or "").strip():
                ui.notify("Type a question first.", type="warning")
                return
            prov = provider.value
            if prov not in advisor.PROVIDERS:
                ui.notify("Choose a provider.", type="warning")
                return
            context = make_context()
            ask_btn.disable()
            spinner.set_visibility(True)
            timer_label.set_text("Waiting for the answer. This can take a few minutes.")
            answer_box.clear()
            try:
                res = await common.io(advisor.ask, prov, context, question.value, model_in.value or None)
            except Exception as e:  # noqa: BLE001
                res = advisor.AdvisorResult(prov, False, f"Unexpected error: {e}", [], 0.0)
            finally:
                ask_btn.enable()
                spinner.set_visibility(False)
                timer_label.set_text("")
            show_answer(res)

        def show_answer(res: Any) -> None:
            with answer_box:
                with ui.row().classes("items-center gap-2"):
                    ui.icon("check_circle" if res.ok else "error").classes("rz-ok" if res.ok else "rz-err")
                    ui.label(f"{advisor.PROVIDER_LABELS.get(res.provider, res.provider)}: "
                             f"{'answered' if res.ok else 'failed'} in {res.seconds:.0f} s") \
                        .classes("text-sm font-semibold")
                if res.command:
                    shown = [c if len(c) < 90 else c[:87] + "..." for c in res.command]
                    ui.label("Command: " + " ".join(f'"{c}"' if " " in c else c for c in shown)) \
                        .classes("text-xs rulz-muted rulz-mono")
                if res.ok:
                    ui.markdown(res.text).classes("w-full")
                else:
                    ui.label(res.text).classes("rz-pre rz-err w-full")

        ask_btn.on_click(do_ask)
