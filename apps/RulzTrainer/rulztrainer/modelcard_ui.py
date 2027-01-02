"""The Model card dialog of the Previous runs tab: pick a LoRA of a finished local run, write a Hugging Face card and
Civitai text into its card/ folder (modelcard.py), and, after an explicit confirm every time, upload the card to
Hugging Face. The dialog only collects choices and shows results; the logic is in modelcard.py."""
from __future__ import annotations

import re
from pathlib import Path

from nicegui import run, ui

from . import modelcard


def _hint(text: str = "", warn: bool = False):
    return ui.label(text).classes("rz-hint" + (" rz-warn" if warn else ""))


def _size(n: int) -> str:
    return f"{n / 1e6:.1f} MB" if n >= 1e6 else f"{max(1, round(n / 1e3))} KB"


async def open_for_job(job_dir, name: str, image_url) -> None:
    """Open the dialog for one run. job_dir: its job folder (None when it is gone); name: the run's label for the
    messages; image_url: webui.image_url (the page's URL for a local image file)."""
    if job_dir is None or not Path(job_dir).is_dir():
        ui.notify(f"{name}: its job folder is gone or holds a later run, so there is nothing to make a card from.",
                  type="warning")
        return
    job_dir = Path(job_dir)
    loras = modelcard.list_loras(job_dir)
    if not loras:
        ui.notify(f"{name}: there is no LoRA file in its job folder (a run fetched from the Fleet often has none "
                  f"here), so there is nothing to make a card of.", type="warning")
        return
    by_name = {d["name"]: d for d in loras}
    options = {d["name"]: f"{d['name']} ({'final, ' if d['final'] else ''}step {d['step'] if d['step'] is not None else '?'})"
               for d in loras}
    st = {"picked": set(), "card": None, "allow_job": False, "busy": False}
    token_needed = modelcard.hub_token() is None

    with ui.dialog() as dlg, ui.card().classes("rz-card gap-3").style("width: 760px; max-width: 94vw; "
                                                                      "max-height: 92vh; overflow: auto"):
        ui.label("Model card").classes("rz-step-title")
        _hint("Writes a Hugging Face model card, Civitai text and a cleaned copy of one LoRA into this run's card "
              "folder. The copy has no folder names, job name or prompts in its header. Nothing is uploaded until "
              "you confirm it below.")
        lora = ui.select(options, value=loras[0]["name"], label="LoRA file").props("dense options-dense outlined") \
            .classes("w-full")
        title = ui.input("Title").props("dense outlined").classes("w-full") \
            .tooltip("The card's heading. Not the job name by default: job names can be a person's name.")
        repo_file = ui.input("Repo file name").props("dense outlined").classes("w-full") \
            .tooltip("The name the LoRA file gets in the card and on Hugging Face.")
        trigger = ui.input("Trigger word").props("dense outlined").classes("w-full") \
            .tooltip("Written on the card as the word that calls the LoRA. May be blank.")
        description = ui.textarea("Description").props("dense outlined autogrow").classes("w-full")
        lic = ui.select(modelcard.LICENSES, value="", label="Licence").props("dense options-dense outlined") \
            .classes("w-full")
        with ui.row().classes("w-full gap-2 no-wrap") as lic_other:
            lic_name = ui.input("Licence name").props("dense outlined").classes("col")
            lic_link = ui.input("Licence link").props("dense outlined").classes("col")
        lic_other.bind_visibility_from(lic, "value", backward=lambda v: v == "other")
        widget = ui.input("Widget prompt").props("dense outlined").classes("w-full") \
            .tooltip("The text shown with each sample image on Hugging Face. Type your own: a probe's prompt is "
                     "never used. Blank uses the trigger word.")
        with ui.row().classes("items-center gap-3"):
            scores_on = ui.switch("Include likeness scores")
            scores_note = _hint("")
        _hint("Sample images: tick the ones to publish. They show the trained subject, so choose what you are happy "
              "to have seen. None are ticked.")
        thumbs = ui.column().classes("w-full gap-2")

        def fill_thumbs() -> None:
            thumbs.clear()
            st["picked"] = set()
            step = by_name[lora.value]["scored_step"]
            found = modelcard.sample_images(job_dir, step)
            groups = {step: found["step"]} if found["step"] else found["all"]
            with thumbs:
                if not any(groups.values()):
                    _hint("This run has no probe renders.")
                for s, paths in groups.items():
                    if not paths:
                        continue
                    if not found["step"]:
                        _hint(f"Step {s}")
                    with ui.row().classes("w-full gap-2"):
                        for p in paths:
                            with ui.column().classes("gap-0 items-center"):
                                ui.image(image_url(p)).props("fit=cover ratio=1").classes("rz-thumb") \
                                    .style("width: 96px; height: 96px")
                                ui.checkbox("", on_change=lambda e, p=p: (st["picked"].add(p) if e.value
                                                                           else st["picked"].discard(p)))

        def lora_changed() -> None:
            d = by_name[lora.value]
            opts = modelcard.default_options(job_dir, d["name"])
            title.value, repo_file.value, trigger.value = opts.title, opts.repo_file, opts.trigger_word
            lic.value, lic_name.value, lic_link.value = opts.license_id, opts.license_name, opts.license_link
            widget.value = ""
            sc = modelcard.matching_scores(job_dir, d["scored_step"], file=d["name"])
            scores_note.text = ("Scores recorded at this step: " + ", ".join(f"{k} {v:.3g}" for k, v in sc.items())
                                if sc else "None recorded for this step.")
            fill_thumbs()

        lora.on_value_change(lambda _: lora_changed())
        allow_box = ui.checkbox("Allow my job name to appear in this card").props("dense")
        allow_box.visible = False
        write_btn = ui.button("Write card", on_click=lambda: do_write())  # the one primary button
        result = ui.column().classes("w-full gap-2")

        # ---- upload
        ui.separator()
        ui.label("Upload to Hugging Face").classes("rz-step-title")
        _hint("Available after a card is written. You confirm every upload; the files sent are listed first.")
        repo = ui.input("Repo id (user/name)").props("dense outlined").classes("w-full")
        private = ui.switch("Private repo", value=True)
        token = ui.input("Hugging Face token (kept in memory only)", password=True, password_toggle_button=True) \
            .props("dense outlined").classes("w-full")
        token.visible = token_needed
        up_btn = ui.button("Upload to Hugging Face", on_click=lambda: do_upload()).props("outline dense no-caps")
        up_btn.set_enabled(False)

        with ui.row().classes("w-full justify-end gap-2"):
            ui.button("Close", on_click=dlg.close).props("flat")

        def current_options() -> modelcard.CardOptions:
            return modelcard.CardOptions(
                source_lora=lora.value, title=(title.value or "").strip(), repo_file=(repo_file.value or "").strip(),
                trigger_word=(trigger.value or "").strip(), description=description.value or "",
                license_id=lic.value or "", license_name=(lic_name.value or "").strip(),
                license_link=(lic_link.value or "").strip(), images=sorted(st["picked"], key=str),
                include_scores=bool(scores_on.value), widget_prompt=(widget.value or "").strip(),
                allow_job_name=bool(allow_box.value))

        def lock(on: bool) -> None:
            """No card rebuilding while a confirm is open or an upload runs: what is confirmed is what is sent."""
            st["busy"] = on
            for el in (write_btn, lora, title, repo_file, trigger, description, lic, lic_name, lic_link, widget,
                       scores_on, allow_box, *(el for el in thumbs.descendants() if isinstance(el, ui.checkbox))):
                el.set_enabled(not on)
            up_btn.set_enabled(not on and st["card"] is not None)

        async def do_write() -> None:
            if st["busy"]:
                return
            if lic.value == "other" and not (lic_name.value or "").strip():
                ui.notify("Give the licence a name, or pick another licence choice.", type="warning")
                return
            result.clear()
            up_btn.set_enabled(False)
            st["card"] = None
            try:
                card = await run.io_bound(modelcard.write_card, job_dir, current_options())
            except modelcard.CardError as e:
                with result:
                    ui.label("The card was not finished.").classes("rz-warn")
                    if e.problems:
                        for p in e.problems:
                            ui.label(f"{p.where}: {p.message}").classes("rz-hint rz-warn")
                    else:
                        ui.label(str(e)).classes("rz-hint rz-warn")
                    if any(p.level == "warn" for p in e.problems) and all(p.level == "warn" for p in e.problems):
                        allow_box.visible = True
                        _hint("Only the job name was found. Tick the box above and write again to keep it.")
                return
            except Exception as e:  # noqa: BLE001
                with result:
                    ui.label(f"The card could not be written: {e}").classes("rz-hint rz-warn")
                return
            st["card"] = card
            up_btn.set_enabled(True)
            readme = (card / "README.md").read_text(encoding="utf-8")
            body = re.sub(r"\A---\n.*?\n---\n", "", readme, count=1, flags=re.S)
            with result:
                ui.label(f"Card written to {card}").classes("rz-hint")
                _hint("Files for Hugging Face: " + ", ".join(rel for rel, _ in modelcard.upload_list(card))
                      + ". civitai.txt in the same folder is for pasting into Civitai and is never uploaded.")
                ui.label("README.md preview (the YAML header is hidden here)").classes("rz-hint")
                ui.markdown(body).classes("rz-help")

        async def do_upload() -> None:
            card = st["card"]
            if card is None:
                ui.notify("Write the card first.", type="warning")
                return
            if st["busy"]:
                return
            repo_id = (repo.value or "").strip()
            tok = (token.value or "").strip() or None if token_needed else modelcard.hub_token()
            allow = bool(allow_box.value)
            try:
                lock(True)
                try:
                    modelcard._valid_repo_id(repo_id)
                    problems = modelcard.privacy_scan(card, job_dir, allow_job_name=allow)
                    if problems:
                        raise modelcard.CardError("The card has problems: " + "; ".join(str(p) for p in problems))
                    info = await run.io_bound(modelcard.confirm_info, card, repo_id, tok, bool(private.value))
                except Exception as e:  # noqa: BLE001
                    ui.notify(f"Not uploaded: {e}", type="negative")
                    return
                public = (info["exists"] and not info["private"]) or (not info["exists"] and not info["create_private"])
                with ui.dialog() as confirm, ui.card().classes("rz-card gap-2").style("width: 560px; max-width: 94vw"):
                    ui.label("Upload this card?").classes("rz-step-title")
                    ui.label(f"Repo: {repo_id}")
                    ui.label("This repo already exists." if info["exists"] else
                             f"This repo does not exist yet and will be created as "
                             f"{'private' if info['create_private'] else 'public'}.").classes("rz-hint")
                    if info["exists"]:
                        ui.label(f"Visibility: {'private' if info['private'] else 'public'} (unchanged)")                             .classes("rz-hint")
                    if public:
                        ui.label("This repo is public: anyone can see these files").classes("rz-warn")
                    ui.label("Files to upload").classes("rz-hint")
                    for rel, size in info["files"]:
                        ui.label(f"{rel} ({_size(size)})").classes("rz-hint")
                    ui.label("README.md replaces any README already in the repo.").classes("rz-hint")
                    with ui.row().classes("w-full justify-end gap-2"):
                        ui.button("Cancel", on_click=lambda: confirm.submit(False)).props("flat")
                        ui.button("Upload", on_click=lambda: confirm.submit(True)).props("outline dense no-caps")
                confirm.open()
                go = await confirm
                confirm.delete()
                if not go:
                    return
                ui.notify("Uploading...")
                try:
                    url = await run.io_bound(lambda: modelcard.upload_card(
                        card, repo_id, tok, bool(private.value), "", allow, confirmed=info))
                except Exception as e:  # noqa: BLE001
                    ui.notify(f"Not uploaded: {e}", type="negative")
                    return
                ui.notify(f"Uploaded: {url}", type="positive")
            finally:
                lock(False)

        lora_changed()
    dlg.open()
    await dlg
    dlg.delete()
