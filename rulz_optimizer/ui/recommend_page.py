"""Recommend tab: model, dataset scan, goals, the settings table with reasons and confidence, and the Export panel."""

from __future__ import annotations

import asyncio
import re
import uuid
import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable

from nicegui import background_tasks, ui

from .. import bridge, caption_check, estimate as estimate_mod, framing, marks, otherpeople, people, race, races, \
    readiness, settings, trainer_keys, yourruns
from . import common
from .common import AppState, Output
from .people_card import PeopleCard
from .ready_card import ReadyCard


CAPTION_FILES_SHOWN = 50  # file names listed under a caption issue before "and N more"
YOUR_RUNS_SHOWN = 5  # runs listed under "Your runs" before "and N more"
HINTS_SHOWN = 5  # hints from other people's runs shown before the rest are folded away
HINTS_TITLE = "Hints from your runs of other people"
HINTS_RULE_LINE = ("From your marks only, no proof of cause: Good runs of at least 2 other people used the value, and a "
                   "larger share of people in Good runs than in Bad. A person is told apart by the trigger word and "
                   "the dataset folder names, and counts once.")
OTHER_RUN_LABEL = "a run of another person"
OTHER_RECIPE_LINE = "These settings come from a run of another person, not of the person on this page."
READING_LINE = "Reading your runs in RulZ AI Trainer's history..."
NO_TRAINER_LINE = "RulZ AI Trainer not found, so your earlier runs cannot be read. Set its folder in Settings."
NO_RUNS_LINE = "No earlier runs of this model and subject in RulZ AI Trainer's history."
# the recipe dialog: what "default" means, the line while the trainer checks it, the start of a refusal, the line
# without a trainer and the status line's note after a recipe used without a check
RECIPE_DEFAULT_LINE = ("Settings marked default were not in your run's saved settings: they take RulZ AI Trainer's "
                       "default, so nothing of the recommendation's set is mixed in.")
RECIPE_CHECKING_LINE = "Checking these settings with RulZ AI Trainer..."
RECIPE_REFUSED = "RulZ AI Trainer does not accept these settings, so nothing was changed: "
RECIPE_UNCHECKED_LINE = "RulZ AI Trainer not found: these settings cannot be checked before they are used."
RECIPE_NOT_CHECKED = "Not checked: RulZ AI Trainer was not found."
RECIPE_COULD_NOT_CHECK = "Not checked: RulZ AI Trainer could not check it ({reason})."
_ERROR_NAME = re.compile(r"^\s*[A-Za-z_][A-Za-z0-9_.]*(Error|Exception): ")  # "ValueError: " before a trainer message
# a validation answer that says the check could not run (bridge._run's timeout / start failure, the helper's import
# failure, a module the trainer's Python lacks), not that the trainer refused the settings
_CHECK_DID_NOT_RUN = re.compile(r"^\s*(Timed out after |Could not start |Could not import the trainer |"
                                r"(ModuleNotFoundError|ImportError): )")


def check_did_not_run(message: str) -> bool:
    """Is a failed bridge.validate answer a check that could not run (then the recipe is used, said to be unchecked)
    rather than a refusal?"""
    return bool(_CHECK_DID_NOT_RUN.match(str(message or "")))


def _plain_error(text: str) -> str:
    """The trainer's message without the exception's name in front."""
    return _ERROR_NAME.sub("", str(text or "").strip()) or "no reason given."


def check_config(trainer: Any, cfg: dict, header: str) -> tuple[bool, str]:
    """(ok, message) of the trainer's own validation (bridge.validate) of cfg, written to a temporary folder that is
    removed afterwards. Blocking: run it off the UI thread."""
    from .. import export

    folder = None
    try:
        folder = tempfile.mkdtemp(prefix="rulz-recipe-check-")
        path = export.write(cfg, Path(folder) / "recipe-check.yaml", header)
    except Exception as e:  # noqa: BLE001 - the check never ran: not a refusal
        if folder:
            shutil.rmtree(folder, ignore_errors=True)
        return False, f"Could not start the check: {type(e).__name__}: {e}"
    try:
        return bridge.validate(trainer, path)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


LONG_SUMMARY = 260  # letters: a longer model summary is cut in the new look, where it stands in a narrow column


def summary_text(text: str) -> None:
    """The model's summary. In the new look a long one shows its first lines and a More button; the old look has the
    width for all of it."""
    label = ui.label(text).classes("text-sm")
    if len(text) <= LONG_SUMMARY:
        return
    label.classes("rz-clamp")

    def flip() -> None:
        more = "rz-clamp" in label.classes
        label.classes(remove="rz-clamp") if more else label.classes(add="rz-clamp")
        btn.set_text("Less" if more else "More")
        btn.props(f'aria-expanded={"true" if more else "false"}')

    btn = common.ghost_button("More", on_click=flip, small=True).classes("rz-new-only self-start rz-more") \
        .props("aria-expanded=false")


def _missing_folders(folders: list[Path]) -> list[str]:
    """The folders that are not there. A sleeping network share can take long to answer: call it off the UI thread."""
    return [str(f) for f in folders if not f.is_dir()]


def _trigger_from(folders: list[Path]) -> str:
    if not folders:
        return ""
    return re.sub(r"[^a-z0-9_]+", "", folders[0].name.lower().replace(" ", ""))


# "Race these": the lines of the dialog
RACE_TWIN_LINE = ("An identical row shows how far two equal runs drift apart, so only a gap bigger than that (at "
                  "least 4 points) counts.")
RACE_COST_LINE = "Every row trains all the steps, so the race costs as much as one run per row."
RACE_NOT_COUNTED_LINE = "Probe renders, model loading and downloads are extra and not counted."
RACE_WEAK_LINE = ("A race on one seed is weak evidence. The Runs tab shows the verdict; repeat it on the second seed "
                  "before trusting a row.")
RACE_SECOND_LINE = "Also run the second seed (saved or queued with the first)"
QUEUE_SECOND_BUTTON = "Queue seed 2 only"
MAYBE_QUEUED_LINE = "It may already be queued. Check the queue before trying again."
QUEUE_AGAIN_BUTTON = "Queue again"
SEED_HANDLED_LINE = "Seed {seed} of this race was queued or dismissed already: nothing was queued."
SEED_FILE_LINE = "The saved config of the second seed is gone or changed: queue the race again."
NOT_COMPARED_LINE = " It was compared with {then}, not with your current {now}."
_busy_seeds: set[str] = set()  # second seeds being queued right now, in any tab
_unclear_races: set[tuple[str, str]] = set()  # (races.json, race job) whose first seed may or may not be queued
PAGE_CHANGED_LINE = "The page changed: nothing more was done."
# after switching to another saved person: what an export started before says, without naming anyone
SWITCHED_DONE_LINE = "An export started before you switched person has finished."
SWITCHED_FAILED_LINE = "An export started before you switched person did not finish. Check the queue."
HIDDEN_SEEDS_LINE = "Second seeds waiting for other datasets: {n}. Pick that person to see them."
# the dataset check under the scan
NO_CHECK_LINE = "No dataset check yet."
CHECK_STALE_LINE = "The photos changed since this check."
CHECK_NO_TRAINER_LINE = "RulZ AI Trainer not found: set its folder in Settings to read or run its dataset check."
CHECK_READING_LINE = "Reading the trainer's saved dataset check..."
CHECK_READS = 3  # saved checks read at the same time
CHECK_CONFIRM = ("It runs on the CPU (no GPU) and can take many minutes. It writes a .rulz_cache folder inside the "
                 "dataset folder, as the trainer's Dataset page does, and may download the face and pose detector "
                 "models the first time.")
FRAME_WORDS = (("headshot", "Headshots"), ("upper", "Waist-up"), ("full", "Full body"), ("unknown", "Unknown"))


def race_blocker(rec: Any) -> str:
    """Why this recommendation cannot be raced (no probes, no face or body references, resume, ...), else ""."""
    try:
        race.race_config(rec.config(), [{"name": race.CURRENT}, {"name": race.TWIN}])
    except ValueError as e:
        return str(e)
    return ""


class DatasetCheck:
    """The trainer's dataset check under the scan: for each dataset folder its saved report (framing counts, the
    trainer's own warnings, the knowledge's rules that apply) and a button that runs the check. Everything that blocks
    runs off the UI thread. `alive()` turns false when the dataset or the page changed: nothing more is drawn then and
    a running check is cancelled."""

    def __init__(self, box: Any, folders: list[Path], trainer: Any, knowledge: Any,
                 resolutions: Callable[[], list | None], alive: Callable[[], bool]) -> None:
        self.box, self.folders, self.trainer, self.knowledge = box, list(folders), trainer, knowledge
        self.resolutions, self.alive = resolutions, alive
        self.cols: dict[str, Any] = {}
        self.results: dict[str, dict] = {}  # folder -> the last answer that holds a report (or the reading error)
        self.notes: dict[str, str] = {}  # folder -> why the last run gave no report
        self.running: str | None = None
        self.cancel_flag = False
        self.prog: dict[str, Any] = {"fraction": 0.0, "text": ""}
        self.bar = self.ptext = self.timer = None
        self.on_change: Callable[[], None] | None = None  # the page's summary follows every redraw
        with self.box:
            with ui.row().classes("items-center gap-2 no-wrap"):
                ui.icon("fact_check").classes("rz-sec-icon")
                ui.label("Dataset check").classes("text-sm font-semibold")
            ui.label("The trainer's own check of the photos: framing, face size and its warnings.") \
                .classes("text-xs rulz-muted")
            for folder in self.folders:
                self.cols[str(folder)] = ui.column().classes("w-full gap-1")
        self.redraw_all()

    def live(self) -> bool:
        return self.alive() and not self.box.is_deleted

    def redraw_all(self) -> None:
        for key in self.cols:
            self.draw(key)

    async def load(self) -> None:
        """Read the saved report of every folder (off the UI thread), drawing each as it arrives. Each report starts the
        trainer's Python, so a few are read at the same time."""
        slots = asyncio.Semaphore(CHECK_READS)

        async def read(folder: Path) -> None:
            key = str(folder)
            async with slots:
                if not self.live():
                    return
                try:
                    res = await common.io(bridge.dataset_check_report, self.trainer, folder)
                except Exception as e:  # noqa: BLE001
                    res = {"ok": False, "message": f"Could not read the dataset check: {e}"}
            if not self.live() or self.running == key or key in self.results:
                return  # the page changed, or a check was run meanwhile: its report is newer
            self.results[key] = res if isinstance(res, dict) else {"ok": False, "message": "No answer."}
            self.draw(key)

        await asyncio.gather(*(read(folder) for folder in self.folders))

    def states(self) -> list[tuple]:
        """(folder name, readiness state, framing view or None) of every folder."""
        out = []
        for key in self.cols:
            res = self.results.get(key)
            view = None
            if self.running == key or res is None:
                state = readiness.RUNNING
            elif not res.get("ok"):
                state = readiness.NOT_RUN
            else:
                view = framing.framing_view(res.get("report"), self.knowledge)
                state = readiness.NOT_RUN if not view.has_report else \
                    readiness.OUT_OF_DATE if view.stale else readiness.DONE
            out.append((Path(key).name or key, state, view))
        return out

    def draw(self, key: str) -> None:
        if self.on_change is not None:
            self.on_change()
        col = self.cols.get(key)
        if col is None or col.is_deleted:
            return
        col.clear()
        res = self.results.get(key)
        with col:
            if len(self.folders) > 1:
                ui.label(Path(key).name or key).classes("text-sm font-semibold")
            if res is None:
                ui.label(CHECK_READING_LINE).classes("text-xs rulz-muted")
                return
            if not res.get("ok"):
                ui.label(str(res.get("message") or "The dataset check could not be read.")).classes("text-sm rulz-muted")
                return
            view = framing.framing_view(res.get("report"), self.knowledge)
            if not view.has_report:
                ui.label(NO_CHECK_LINE).classes("text-sm")
            else:
                self.draw_report(view)
            note = self.notes.get(key)
            if note:
                ui.label(note).classes("text-sm rz-warn")
            self.draw_controls(key)

    def draw_report(self, view: Any) -> None:
        when = f" on {view.created}" if view.created else ""
        ui.label(f"{view.count} photos checked{when}.").classes("text-xs rulz-muted")
        if view.stale:
            with ui.row().classes("items-center gap-2 no-wrap"):
                ui.icon("warning").classes("rz-warn")
                ui.label(CHECK_STALE_LINE).classes("text-sm rz-warn")
        with ui.row().classes("gap-6"):
            for key, label in FRAME_WORDS:
                with ui.column().classes("gap-0"):
                    ui.label(f"{view.framing.get(key, 0)} ({view.shares.get(key, 0.0):.0%})").classes("rz-stat-value")
                    ui.label(label).classes("rz-stat-sub")
        if not view.faces_available:
            ui.label("The trainer could not look for faces in this check.").classes("text-xs rulz-muted")
        elif view.measured_faces:
            ui.label(f"{view.small_faces} of {view.measured_faces} measured faces are under "
                     f"{framing.SMALL_FACE_BELOW:.0%} of the picture's height (a distant shot).") \
                .classes("text-xs rulz-muted")
        for text in view.unavailable:
            ui.label(text).classes("text-xs rulz-muted")
        for text in view.warnings:
            with ui.row().classes("items-start gap-2 no-wrap"):
                ui.icon("warning").classes("rz-warn")
                ui.label(text).classes("text-sm rz-warn min-w-0")
        for rule in view.rules:
            with ui.row().classes("items-start gap-2 no-wrap"):
                ui.icon("rule").classes("rulz-muted")
                with ui.column().classes("gap-0 min-w-0"):
                    ui.label(rule.text).classes("text-sm")
                    ui.label(rule.why).classes("text-xs rulz-muted")

    def draw_controls(self, key: str) -> None:
        if self.running == key:
            self.bar = ui.linear_progress(value=float(self.prog["fraction"]), show_value=False).classes("w-full")
            self.ptext = ui.label(str(self.prog["text"])).classes("text-xs rulz-muted")
            common.secondary_button("Cancel", "close", self.cancel, small=True)
            return
        btn = common.secondary_button("Run the trainer's dataset check", "play_arrow",
                                      lambda k=key: self.run(k), small=True)
        if self.running is not None:
            btn.disable()

    def cancel(self) -> None:
        self.cancel_flag = True
        self.prog = {"fraction": self.prog["fraction"], "text": "Cancelling..."}

    def tick(self) -> None:
        """Show the worker's progress (the worker only stores it: widgets are touched from the UI thread alone)."""
        if self.bar is not None and not self.bar.is_deleted:
            self.bar.set_value(max(0.0, min(1.0, float(self.prog["fraction"]))))
        if self.ptext is not None and not self.ptext.is_deleted:
            self.ptext.set_text(str(self.prog["text"]))

    async def run(self, key: str) -> None:
        if self.running is not None:
            return
        wanted = await common.confirm("Run the trainer's dataset check?", "Run the check",
                                      f"{Path(key).name or key}\n\n{CHECK_CONFIRM}")
        if not wanted or not self.live() or self.running is not None:
            return
        resolutions = self.resolutions()
        self.running, self.cancel_flag = key, False
        self.prog = {"fraction": 0.0, "text": "Starting the dataset check..."}
        self.notes.pop(key, None)
        with self.box:
            self.timer = ui.timer(0.3, self.tick)
        self.redraw_all()

        def progress(fraction: float, text: str) -> None:
            self.prog = {"fraction": fraction, "text": text}

        def cancelled() -> bool:
            return self.cancel_flag or not self.alive() or self.box.is_deleted  # a closed page stops the check too

        try:
            res = await common.io(bridge.dataset_check_run, self.trainer, Path(key), resolutions, progress, cancelled)
        except Exception as e:  # noqa: BLE001
            res = {"ok": False, "message": f"The dataset check failed: {e}"}
        finally:
            self.running = None
            self.bar = self.ptext = None
            if self.timer is not None:
                self.timer.cancel()
                self.timer = None
        if not self.live():
            return
        res = res if isinstance(res, dict) else {}
        if res.get("ok") and isinstance(res.get("report"), dict):
            self.results[key] = {"ok": True, "report": res["report"]}
        elif res.get("cancelled"):
            self.notes[key] = "Cancelled: nothing was changed."
        else:
            self.notes[key] = str(res.get("message") or "The dataset check gave no report.")
        self.redraw_all()


def build(state: AppState) -> None:
    from .. import dataset_scan, export, recommend

    knowledge, kerr = common.get_knowledge()
    last = settings.get().last if isinstance(settings.get().last, dict) else {}
    models = knowledge.models if knowledge else {}
    written: dict[str, tuple[int, int] | None] = {}  # the config files this page wrote: only these are replaced without asking
    newest = {"n": 0}  # bumped when the model or the dataset changes: a recommendation made before is dropped
    auto_job = {"name": ""}  # the job name this page filled in: it follows the model and trigger until the user types one
    # "Your runs": gen = the newest history request (an older, slower answer is dropped); status = idle, loading,
    # message (nothing to compare: the line says why) or ready (ev holds the evidence); arch_of = the history's
    # {run id: model family} for the estimate; box = the column of the section
    yours: dict[str, Any] = {"gen": 0, "status": "idle", "message": "", "ev": None, "arch_of": None, "box": None,
                             "others": None, "picked": None}  # picked: the run chosen among other people's
    # the applied changes (recipes and race sides), the newest last, each undone on its own: {"before": the
    # recommendation before it, "label": what was applied, "note": the rest of the line, "kind": "recipe" or "side"}
    applied: list[dict[str, Any]] = []
    raced: dict[str, Any] = {"data": {}}  # races.json as last read
    pending: dict[str, dict] = {}  # id (the races.json key) -> a second seed that still has to be queued
    # saved people: pick = bumped by every pick (an export from before then says nothing about its files); only = after
    # a pick, the dataset folders whose second seeds may be shown
    person: dict[str, Any] = {"pick": 0, "only": None, "filling": False}
    scanning = {"gen": 0, "on": False}  # the newest scan: a slower, older one is thrown away
    captions: dict[str, Any] = {"state": readiness.NOT_RUN, "issues": [], "warning": ""}
    checks: dict[str, Any] = {"view": None}  # the DatasetCheck on the page
    ready: dict[str, Callable[[], None]] = {"draw": lambda: None}  # set once every field exists
    dialogs: list[Any] = []  # the race and apply dialogs, closed when another person is picked

    head: dict[str, Any] = {}  # the new look's page header: its line under the title

    def build_head() -> None:
        from .new.frame import head as page_head
        _title, head["line"], actions = page_head("Recommend", "")
        with actions:
            btn = common.secondary_button("Open RulZ AI Trainer", "open_in_new")
        head["out"] = Output()
        btn.on_click(lambda: common.start_webui(btn, head["out"]))
        show_head()

    def show_head() -> None:
        from .new.frame import set_line
        parts = []
        m = models.get(state.model_id or "")
        if state.model_id:
            parts.append(m.name if m else state.model_id)
        if state.scan is not None:
            parts.append(f"{state.scan.image_count} images")
        trigger_box, vram_box = inputs.get("trigger"), inputs.get("vram")
        trigger = (trigger_box.value or "").strip() if trigger_box is not None else ""
        if trigger:
            parts.append(f'trigger "{trigger}"')
        if vram_box is not None and vram_box.value:
            parts.append(f"{float(vram_box.value):.0f} GB")
        set_line(head.get("line"), " · ".join(parts))

    inputs: dict[str, Any] = {}  # the fields show_head reads, once they exist
    empty: dict[str, Any] = {}  # the new look's empty state of the results
    go: dict[str, Any] = {}  # the new look's own Recommend settings button

    def promote_rec(primary: bool) -> None:
        for btn in (rec_btn, go.get("btn")):
            if btn is not None and not btn.is_deleted:
                common.promote(btn, primary)

    def show_empty() -> None:
        box = empty.get("box")
        if box is not None and not box.is_deleted:
            box.set_visibility(state.rec is None)

    common.new_part(state, build_head)
    state.on_context_change.append(lambda: show_head() if head else None)

    if kerr:
        common.banner(f"{kerr} The real knowledge base is added separately; until then pick a model by its id and "
                      "no recommendation can be made.", "warning", "info")

    # ------------------------------------------------------------------ model
    with common.section("Model", "memory", "The RulZ AI Trainer architecture to train a character LoRA on.",
                        step=1) as model_card:
        options = {mid: f"{m.name} ({mid})" for mid, m in models.items()} or {a: a for a in common.arch_ids()}
        first = last.get("model") if last.get("model") in options else (next(iter(options), None))
        state.model_id = first
        model_select = ui.select(options, value=first, label="Model").props("outlined dense").classes("w-full max-w-xl")
        variant_select = ui.select({}, label="Variant", value=None).props("outlined dense clearable") \
            .classes("w-full max-w-xl")
        summary_box = ui.column().classes("w-full gap-2")
        filling = {"on": False}  # show_model is setting the variant: not the user's choice

        def variant_picked() -> None:
            if not filling["on"]:
                remember_variant(model_select.value, variant_select.value)

        variant_select.on_value_change(lambda _: variant_picked())

        def show_model() -> None:
            mid = model_select.value
            if mid != state.model_id:
                reset_result()  # a recommendation for another model must not be shown or exported for this one
            state.model_id = mid
            m = models.get(mid)
            variants = {v["id"]: v.get("label", v["id"]) for v in (m.variants if m else [])}
            saved = settings.get().last.get("variants", {}).get(mid)
            filling["on"] = True
            try:
                variant_select.set_options(variants, value=saved if saved in variants else next(iter(variants), None))
            finally:
                filling["on"] = False
            variant_select.set_visibility(bool(variants))
            summary_box.clear()
            with summary_box:
                if not m:
                    ui.label("No knowledge for this model.").classes("rulz-muted")
                    return
                summary_text(m.summary or "")
                if m.facts:
                    with ui.expansion(f"Facts ({len(m.facts)})", icon="fact_check").classes("w-full"):
                        for f in m.facts:
                            with ui.row().classes("items-start gap-2 no-wrap"):
                                common.conf_chip(f.get("confidence"))
                                ui.label(f.get("text", "")).classes("text-sm")
            settings.remember("model", mid)
            state.changed()

        model_select.on_value_change(lambda _: show_model())
        show_model()

    # ------------------------------------------------------------------ dataset
    with common.section("Dataset", "photo_library",
                        "Folders of images (or clips) and their caption files. One folder per line.",
                        step=2) as dataset_card:
        folders_box = ui.textarea(label="Dataset folders", value="\n".join(last.get("folders", []) or [])) \
            .props("outlined dense autogrow").classes("w-full max-w-3xl")
        with ui.row().classes("items-center gap-3"):
            trigger_in = ui.input(label="Trigger word", value=last.get("trigger", "")) \
                .props("outlined dense").classes("w-60")
            scan_btn = common.secondary_button("Scan folders", "search")
            scan_spinner = ui.spinner(size="sm")
            scan_spinner.set_visibility(False)
        ready_card = ReadyCard(lambda word: trigger_in.set_value(word), lambda: detect_vram())
        scan_box = ui.column().classes("w-full gap-2")
        caption_box = ui.column().classes("w-full gap-2")  # the caption issues of the scan, under its results
        caption_slot = {"n": 0}  # the newest caption check: an older, slower one is dropped
        check_box = ui.column().classes("w-full gap-2")  # the trainer's dataset check of the scanned folders
        check_slot = {"n": 0}  # the newest drawing of it: an older one stops (and cancels a running check)

        def show_scan() -> None:
            scan_box.clear()
            sc = state.scan
            with scan_box:
                if sc is None:
                    return
                with ui.row().classes("gap-6"):
                    for label, value in (("Images", sc.image_count), ("Videos", len(sc.videos)),
                                         ("Captioned", f"{sc.captioned}/{sc.image_count}"
                                          + (f" (+{sc.json_only} .json)" if sc.json_only else "")),
                                         *([("Captioned clips", f"{sc.videos_captioned}/{len(sc.videos)}"
                                            + (f" (+{sc.videos_json_only} .json)" if sc.videos_json_only else ""))]
                                           if sc.videos else []),
                                         ("Median MP", f"{sc.median_mp:.2f}"), ("Shortest side", f"{sc.min_side} px"),
                                         ("Near-duplicates", len(sc.duplicates)), ("Under 512 px", len(sc.small))):
                        with ui.column().classes("gap-0"):
                            ui.label(str(value)).classes("rz-stat-value")
                            ui.label(label).classes("rz-stat-sub")
                if sc.aspect_buckets:
                    ui.label("Aspect ratios: " + ", ".join(f"{k}: {v}" for k, v in sc.aspect_buckets.items())) \
                        .classes("text-xs rulz-muted")
                if sc.trigger_found:
                    ui.label(f"Trigger word found in the captions: {sc.trigger_found}").classes("text-xs rulz-muted")
                for w in sc.warnings:
                    with ui.row().classes("items-center gap-2 no-wrap"):
                        ui.icon("warning").classes("rz-warn")
                        ui.label(w).classes("text-sm rz-warn")
            refresh_captions()
            refresh_check()

        def refresh_check() -> None:
            """Draw the trainer's dataset check of the scanned folders under the scan results. A new scan (or a reset)
            draws it again; the one before stops, and a check it was running is cancelled."""
            check_slot["n"] += 1
            mine = check_slot["n"]
            check_box.clear()
            checks["view"] = None
            if state.scan is None or not state.folders:
                return
            trainer = common.get_trainer()
            if trainer is None:
                with check_box:
                    ui.label(CHECK_NO_TRAINER_LINE).classes("text-xs rulz-muted")
                return

            def resolutions() -> list | None:
                rec = state.rec
                choice = rec.choices.get("resolutions") if rec is not None else None
                value = choice.value if choice is not None else None
                return value if isinstance(value, list) else None

            view = DatasetCheck(check_box, state.folders, trainer, knowledge, resolutions,
                                lambda: check_slot["n"] == mine)
            view.on_change = lambda: ready["draw"]()
            checks["view"] = view
            background_tasks.create(view.load())

        def refresh_captions() -> None:
            """Show the caption issues of the current scan under its results. Called after a scan and when the trigger
            word changes; the check runs off the UI thread and a slower, older one does not overwrite a newer one."""
            caption_slot["n"] += 1
            mine = caption_slot["n"]
            sc, box = state.scan, caption_box
            if sc is None:
                box.clear()
                captions.update(state=readiness.NOT_RUN, issues=[], warning="")
                ready["draw"]()
                return
            trigger = (trigger_in.value or "").strip() or None
            captions.update(state=readiness.RUNNING, issues=[], warning="")
            ready["draw"]()

            async def run_check() -> None:
                if mine != caption_slot["n"]:
                    return  # asked for again before this one started: only the newest one reads the captions
                try:
                    issues = await common.io(caption_check.check_captions, sc, trigger)
                except Exception as e:  # noqa: BLE001
                    issues, failed = [], f"Could not check the captions: {e}"
                else:
                    failed = ""
                if mine != caption_slot["n"]:
                    return
                captions.update(state=readiness.NOT_RUN if failed else readiness.DONE, issues=issues,
                                warning=dataset_scan.trigger_warning(sc.trigger_found, trigger) or "")
                ready["draw"]()
                box.clear()
                with box:
                    warning = dataset_scan.trigger_warning(sc.trigger_found, trigger)
                    if warning:
                        with ui.row().classes("items-center gap-2 no-wrap"):
                            ui.icon("warning").classes("rz-warn")
                            ui.label(warning).classes("text-sm rz-warn")
                    if failed:
                        ui.label(failed).classes("text-xs rulz-muted")
                    for issue in issues:
                        with ui.column().classes("w-full gap-0"):
                            with ui.row().classes("items-center gap-2 no-wrap"):
                                ui.icon("warning").classes("rz-warn")
                                ui.label(issue.detail).classes("text-sm rz-warn")
                            names = [common.shown(p.name) for p in issue.files]
                            with ui.expansion("Show files", icon="folder_open").classes("w-full text-sm"):
                                for name in names[:CAPTION_FILES_SHOWN]:
                                    ui.label(name).classes("text-xs rulz-muted rulz-mono")
                                if len(names) > CAPTION_FILES_SHOWN:
                                    ui.label(f"and {len(names) - CAPTION_FILES_SHOWN} more") \
                                        .classes("text-xs rulz-muted")

            background_tasks.create(run_check())

        trigger_in.on_value_change(lambda _: refresh_captions())

        async def do_scan() -> None:
            folders = common.parse_folders(folders_box.value)
            if not folders:
                ui.notify("Enter at least one dataset folder.", type="warning")
                return
            scanning.update(gen=scanning["gen"] + 1, on=True)
            mine = scanning["gen"]
            scan_btn.disable()
            rec_btn.disable()  # a recommendation made while the scan runs would be for the old dataset
            reset_result()  # and the old Export card is for the old dataset: hide it while the scan runs
            check_slot["n"] += 1  # the old dataset's check stops, and goes
            check_box.clear()
            checks["view"] = None
            scan_spinner.set_visibility(True)
            ready["draw"]()
            try:
                missing = await common.io(_missing_folders, folders)
                if mine != scanning["gen"]:
                    return  # another person was picked: this scan is not for the page any more
                if missing:
                    ui.notify("Not a folder: " + ", ".join(missing), type="negative")
                    return
                trigger = (trigger_in.value or "").strip() or _trigger_from(folders)
                found = await common.io(dataset_scan.scan, folders)
                if mine != scanning["gen"]:
                    return
                state.scan = found
                state.folders = folders
                if person["only"] is not None and not people.norm_set(folders) <= person["only"]:
                    _missing, person["only"] = await common.io(look_at, [str(f) for f in folders])
                    if mine != scanning["gen"]:
                        return
                    draw_pending()
                if not trigger_in.value:
                    trigger_in.set_value(trigger)
                settings.get().last["folders"] = [str(f) for f in folders]
                settings.get().last["trigger"] = trigger_in.value or ""
                settings.save_quietly()
            except Exception as e:  # noqa: BLE001
                if mine == scanning["gen"]:
                    ui.notify(f"Scan failed: {e}", type="negative")
            finally:
                if mine == scanning["gen"]:
                    scanning["on"] = False
                    scan_btn.enable()
                    rec_btn.enable()
                    scan_spinner.set_visibility(False)
                    ready["draw"]()
            if mine != scanning["gen"]:
                return
            show_scan()
            state.changed()

        scan_btn.on_click(do_scan)

    # ------------------------------------------------------------------ goals
    with common.section("Goals", "flag", "What the LoRA is for and where it will train.", step=3) as goals_card:
        with ui.row().classes("items-end gap-6 w-full"):
            goal = ui.toggle({"likeness": "Likeness", "balanced": "Balanced", "quick": "Quick test"},
                             value=_one_of(last.get("goal"), ("likeness", "quick"), "balanced")).props("no-caps unelevated")
            focus = ui.toggle({"face": "Face only", "face_body": "Face and body"},
                              value=_one_of(last.get("focus"), ("face",), "face_body")).props("no-caps unelevated")
            target = ui.toggle({"local": "This PC", "vast": "vast.ai"}, value=_one_of(last.get("target"), ("vast",), "local")) \
                .props("no-caps unelevated")
            vram = ui.number(label="GPU memory (GB)", value=last.get("vram_gb"), min=0, format="%.0f") \
                .props("outlined dense").classes("w-48")
            detect = common.ghost_button("Detect", "memory", small=True)
            ui.label("Likeness: most faithful identity. Balanced: identity that still follows prompts, clothes and "
                     "scenes. Quick test: a fast first try.").classes("text-xs rulz-muted w-full")
        base_cfg = common.hinted(ui.input(label="Base config (optional)", value=last.get("base_config", ""))
                                 .props("outlined dense clearable").classes("w-full max-w-3xl"),
                                 "A RulZ AI Trainer config.yaml whose model and hardware settings are kept.")

        async def detect_vram() -> None:
            v = await common.io(common.detect_vram_gb)
            if v:
                vram.set_value(v)
            else:
                ui.notify("No NVIDIA GPU found with nvidia-smi. Type the memory of the card you will train on.",
                          type="warning")

        detect.on_click(detect_vram)
        with ui.row().classes("items-center gap-3 rz-old-only"):  # the new look has its own under the steps (build_go)
            rec_btn = common.primary_button("Recommend settings", "auto_fix_high")

    # ------------------------------------------------------------------ result
    result_box = ui.column().classes("w-full gap-3")

    # ------------------------------------------------------------------ export
    export_card = common.section("Export", "ios_share", "Save the config, or hand it to RulZ AI Trainer.") \
        .classes("rz-export")
    export_card.set_visibility(False)
    with export_card:
        job_in = ui.input(label="Job name").props("outlined dense").classes("w-80")
        with ui.row().classes("items-start gap-2 flex-wrap"):
            save_btn = common.secondary_button("Save YAML", "save")  # becomes the one red button once there is a recommendation
            val_btn = common.secondary_button("Validate", "rule")
            with ui.column().classes("gap-1 items-start max-w-xs"):
                q_local = common.secondary_button("Queue locally", "playlist_add")
                local_estimate = ui.column().classes("gap-0")  # the time estimate for this PC
            with ui.column().classes("gap-1 items-start max-w-xs"):
                q_vast = common.secondary_button("Queue on vast.ai", "cloud_upload")
                vast_estimate = ui.column().classes("gap-0")  # the time and cost estimate for a rented GPU
            webui_btn = common.ghost_button("Open RulZ AI Trainer", "open_in_new") \
                .classes("rz-old-only")  # the new look has it in the page header
        out = Output()
        trainer_line = ui.label("").classes("text-xs rulz-muted")
        ui.label("The local queue only starts runs while the RulZ AI Trainer WebUI is running. The vast.ai queue "
                 "copies the dataset to the instance and starts the run on the first idle one, while the WebUI's "
                 "Fleet tab (or the fleet daemon) is watching.").classes("text-xs rulz-muted")
        instances_box = ui.column().classes("gap-0")

    # the new look puts the inputs in a column beside the results (a grid in CSS); the old look stacks them as before
    rec_grid = ui.column().classes("rz-rec-grid w-full gap-3")
    with rec_grid:
        inputs_col = ui.column().classes("rz-rec-inputs w-full gap-3")
        results_col = ui.column().classes("rz-rec-results w-full gap-3")
    people_card = PeopleCard(lambda entry: pick_person(entry))
    for card in (people_card.card, model_card, dataset_card, goals_card):
        card.move(inputs_col)
    result_box.move(results_col)
    export_card.move(results_col)
    with results_col:
        pending_box = ui.column().classes("w-full gap-2")

    def build_empty() -> None:
        from .new.frame import empty_state
        empty["box"] = empty_state("sliders-horizontal", "No recommendation yet",
                                   "Pick the model, scan your dataset folders and set your goals, then press "
                                   "Recommend settings. The settings table and the export show up here.")
        show_empty()

    def build_go() -> None:
        go["btn"] = common.primary_button("Recommend settings", "auto_fix_high", do_recommend) \
            .bind_enabled_from(rec_btn, "enabled")
        promote_rec(state.rec is None)

    with results_col:
        common.new_part(state, build_empty)
    with inputs_col:
        common.new_part(state, build_go, "rz-rec-go")
    inputs.update(trigger=trigger_in, vram=vram)
    trigger_in.on_value_change(lambda _: show_head() if head else None)
    vram.on_value_change(lambda _: show_head() if head else None)

    def show_instances() -> None:
        instances_box.clear()
        items = bridge.fleet_instances()
        with instances_box:
            if items:
                ui.label("vast.ai instances the fleet knows:").classes("text-xs rulz-muted")
                for it in items:
                    state_txt = "gone" if it["gone"] else (it["status"] or "?")
                    ui.label(f"#{it['id']} {it['label']} {it['gpu']} ({state_txt})").classes("text-xs rulz-muted")

    estimate_gen = {"n": 0}  # the newest estimate request: an older, slower one must not overwrite it

    def estimate_inputs(rec: Any) -> tuple[str, int, Any, int | None, str | None]:
        cfg = rec.config()

        def whole(value: Any) -> int | None:
            return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None

        m = models.get(rec.model_id)
        return rec.model_id, int(rec.steps), estimate_mod.training_sizes(cfg), whole(cfg.get("batch_size")), \
            (m.name if m else None)

    def estimate_both(arch: str, steps: int, resolution: Any, batch_size: int | None,
                      name: str | None, arch_of: dict | None = None) -> tuple[Any, Any]:
        """Both estimates from the user's earlier runs (reads their files: runs in a worker thread). arch_of: the run
        history's {run id: model family}, which lets runs started with the family on Auto count."""
        roots = common.run_roots()
        speeds = estimate_mod.run_speeds(roots) if arch_of is None else estimate_mod.run_speeds(roots, arch_of=arch_of)
        local = estimate_mod.estimate(arch, steps, resolution, batch_size, "local", speeds, None, name)
        vast = estimate_mod.estimate(arch, steps, resolution, batch_size, "vast", speeds,
                                     bridge.fleet_instances(), name)
        return local, vast

    def show_estimate_line(box: Any, est: Any, failed: str = "") -> None:
        box.clear()
        with box:
            if failed or est is None:
                ui.label(failed or "No estimate yet.").classes("text-xs rulz-muted")
                return
            ui.label(est.text).classes("text-xs rulz-muted")
            if est.notes:  # a visible line, not only a tooltip, so keyboard users can read it too
                ui.label(" ".join(est.notes)).classes("text-xs rulz-faint")

    async def refresh_estimates(rec: Any) -> None:
        estimate_gen["n"] += 1
        mine = estimate_gen["n"]
        for box in (local_estimate, vast_estimate):
            box.clear()
            with box:
                ui.label("Estimating the training time...").classes("text-xs rulz-muted")
        try:
            local, vast = await common.io(estimate_both, *estimate_inputs(rec), yours["arch_of"])
        except Exception as e:  # noqa: BLE001
            local = vast = None
            failed = f"Could not estimate the time: {e}"
        else:
            failed = ""
        if mine != estimate_gen["n"] or state.rec is None:
            return  # another recommendation (or a reset) came meanwhile
        show_estimate_line(local_estimate, local, failed)
        show_estimate_line(vast_estimate, vast, failed)

    def collect_goals() -> Any:
        base = common.clean_path(base_cfg.value or "")
        g = recommend.Goals(goal=goal.value, focus=focus.value, target=target.value,
                            vram_gb=float(vram.value) if vram.value else None,
                            trigger=(trigger_in.value or "").strip() or None,
                            variant=variant_select.value or None,
                            base_config=settings.expand(base) if base else None,
                            preview_recipe=bridge.preview_recipe_for(common.get_trainer()))
        return g

    def remember_variant(mid: str | None, variant: str | None) -> None:
        """Remember the variant of this model (cleared: the next visit starts with the first one again)."""
        if not mid:
            return
        saved = dict(settings.get().last.get("variants", {}))
        if variant:
            saved[mid] = variant
        else:
            saved.pop(mid, None)
        if saved or "variants" in settings.get().last:
            settings.remember("variants", saved)

    def remember_goals() -> None:
        s = settings.get()
        s.last.update({"goal": goal.value, "focus": focus.value, "target": target.value,
                       "vram_gb": vram.value, "base_config": base_cfg.value or "",
                       "trigger": (trigger_in.value or "").strip()})
        settings.save_quietly()

    def reset_result() -> None:
        """Forget the recommendation and everything shown for it (the table, the Export card, the red button)."""
        newest["n"] += 1
        estimate_gen["n"] += 1
        yours.update(gen=yours["gen"] + 1, status="idle", message="", ev=None, arch_of=None, box=None, others=None,
                     picked=None)
        applied.clear()
        state.rec = None
        result_box.clear()
        written.clear()  # files of another model or dataset are not replaced without asking
        export_card.set_visibility(False)
        common.promote(save_btn, False)
        promote_rec(True)
        show_empty()
        ready["draw"]()

    def show_result() -> None:
        result_box.clear()
        show_empty()
        ready["draw"]()
        rec = state.rec
        if rec is None:
            return
        ev = yours["ev"] if yours["status"] == "ready" else None
        dataset = (f"{rec.steps} steps for {len(state.scan.images)} images." if state.scan else
                   f"{rec.steps} steps. No dataset scanned: uses defaults for the dataset size.")
        with result_box:
            with common.section("Recommended settings", "tune", dataset):
                draw_applied()
                for w in rec.warnings:
                    with ui.row().classes("items-center gap-2 no-wrap"):
                        ui.icon("warning").classes("rz-warn")
                        ui.label(w).classes("text-sm rz-warn")
                        if w == recommend.NO_VRAM_WARNING and rec.goals.target == "local":
                            common.ghost_button("Detect", "memory", detect_vram, small=True)
                for n in rec.notes:
                    ui.label(n).classes("text-sm rulz-muted")
                k = knowledge
                rows = []
                raceable = race.raceable(k, rec.model_id) if k else {}
                blocked = race_blocker(rec) if raceable else ""
                for key, c in rec.choices.items():
                    srcs = common.source_texts(k, rec.model_id, c.sources)
                    if not srcs and c.origin == "trainer_wizard":
                        srcs.append(common.WIZARD_SOURCE)
                    mine_run = c.origin in (yourruns.YOUR_RUN, yourruns.OTHER_RUN)
                    # another person's job name stays out of the table (the chip's tip)
                    run_job = None if not mine_run else "" if c.origin == yourruns.OTHER_RUN else \
                        getattr(c, "run_job", "") or ""
                    note = yourruns.setting_line(ev, key, c.value) if ev is not None else None
                    race_info = None
                    if key in raceable and c.confidence == "DISP" and not mine_run:
                        race_info = {"blocked": blocked} if blocked else {"on_click": lambda key=key: ask_race(rec, key)}
                    result = raced_row(rec, key) if key in raceable else {}
                    result["mine"] = isinstance(c, races.RaceChoice)
                    rows.append((key, common.fmt_value(c.value), c.why or "", c.confidence, "; ".join(srcs), note,
                                 run_job, race_info, result))
                common.settings_table(rows)
            with common.section("Your runs", "history",
                                "Earlier runs of this model and subject in RulZ AI Trainer's history."):
                yours["box"] = ui.column().classes("w-full gap-2")
                draw_yours()
            if rec.evaluate:
                with common.section("How to judge the checkpoints", "visibility"):
                    common.evaluate_lines(rec.evaluate)
            if rec.open_questions:
                with common.section("Open questions", "help_outline", "Nobody has settled these."):
                    for q in rec.open_questions:
                        ui.label(f"- {q}").classes("text-sm")
            with ui.row().classes("gap-2"):
                common.secondary_button("Ask an AI about this", "psychology", lambda: ask_ai())

    def ask_ai() -> None:
        state.focus = "rec"
        state.changed()
        state.goto("advisor")

    # ------------------------------------------------------------------ your runs
    def load_history() -> tuple[Any, dict]:
        """(the history answer, the marks), or (None, {}) without a trainer. Reads files: runs in a worker thread."""
        trainer = common.get_trainer()
        if trainer is None:
            return None, {}
        return bridge.history_runs(trainer), marks.load_marks()

    def trigger_for(rec: Any) -> str | None:
        """The trigger word the recommendation uses (recommend() already cleaned a folder-derived one), else the goals'
        trigger."""
        choice = rec.choices.get("trigger_word")
        return (choice.value if choice is not None else None) or (rec.goals.trigger if rec.goals else None)

    def subject_for(rec: Any) -> str:
        """trigger_for(rec), else the first scanned folder's name."""
        return yourruns.subject_of(trigger_for(rec), [f.name for f in state.folders])

    def begin_yours() -> int:
        """A new history request: every older answer is dropped from now on; the section reads "Reading your runs..."."""
        yours.update(gen=yours["gen"] + 1, status="loading", message="", ev=None, arch_of=None, others=None)
        return yours["gen"]

    # ------------------------------------------------------------------ the applied change, and your races
    def draw_applied() -> None:
        if not applied:
            return
        change = applied[-1]
        with ui.row().classes("items-center gap-2"):
            ui.icon("check_circle").classes("rulz-muted")
            ui.label(change["label"] + (f" {change['note']}" if change["note"] else "")).classes("text-sm")
            common.ghost_button("Undo", "undo", undo_applied, small=True)

    def apply_change(before: Any, new_rec: Any, label: str, note: str, kind: str) -> None:
        applied.append({"before": before, "label": label, "note": note, "kind": kind})
        state.rec = new_rec
        out.show("")
        show_result()
        state.changed()

    def undo_applied() -> None:
        if not applied or state.rec is None:
            return
        state.rec = applied.pop()["before"]
        out.show("")
        show_result()
        state.changed()

    async def load_races() -> None:
        """Read races.json off the UI thread; redraw the table when a result of this model appeared or went."""
        try:
            data = await common.io(races.load)
        except Exception:  # noqa: BLE001 - the page works without it
            return
        old, raced["data"] = raced["data"], data
        rec = state.rec
        if rec is None or data == old:
            return
        if any(e["model"] == rec.model_id and e.get("outcome") for d in (old, data) for e in d.values()):
            show_result()

    def raced_row(rec: Any, key: str) -> dict:
        """The result of your race of this setting for the table row: {"line", "on_click"} ({} without one)."""
        # the folders as the export writes them (links and mapped drives resolved), which is what a race entry holds
        folders = race.dataset_folders(rec.config()) or [
            str(f) for f in (state.scan.folders if state.scan else common.parse_folders(folders_box.value))]
        found = races.latest(raced["data"], rec.model_id, key, subject_for(rec), folders)
        if found is None:
            return {}
        entry, same_person = found
        result = {"line": races.line(entry, same_person)}
        value = race._effective(rec.config(), key)
        compared = yourruns.same_value(value, entry["current"])
        if not compared and not isinstance(rec.choices.get(key), races.RaceChoice):
            result["line"] += NOT_COMPARED_LINE.format(then=yourruns.fmt_value(entry["current"]),
                                                       now=yourruns.fmt_value(value))
        side = races.winner(entry) if same_person and compared else None
        new = races.changes(rec, entry["sides"][side]) if side else {}
        if new:
            result["on_click"] = lambda key=key, side=side, new=new: ask_side(rec, key, side, new)
        return result

    state.on_races_changed.append(lambda: background_tasks.create(load_races()))

    async def load_yours(mine: int) -> None:
        """Read the history and the marks off the UI thread, rank the runs of this model and subject, draw them, and
        refresh the estimate with the history's model families. An answer that is no longer the newest is dropped."""
        message, ev, arch_of, others = "", None, None, None
        try:
            history, saved = await common.io(load_history)
            if history is None:
                message = NO_TRAINER_LINE
            elif not history.get("ok"):
                message = str(history.get("message") or "RulZ AI Trainer's history could not be read.")
            else:
                rec = state.rec
                if mine != yours["gen"] or rec is None:
                    return
                # without a scan the folders field still says who is on the page
                folders = [str(f) for f in state.folders or common.parse_folders(folders_box.value)]
                subject = subject_for(rec)
                others = await common.io(otherpeople.collect, history, saved, rec.model_id, trigger_for(rec), folders)
                ev = await common.io(yourruns.evidence, history, saved, rec.model_id, subject, others.others)
                arch_of = yourruns.arch_map(history)
        except Exception as e:  # noqa: BLE001
            message = f"Could not read your runs: {e}"
        if mine != yours["gen"] or state.rec is None:
            return
        if ev is None:
            yours.update(status="message", message=message)
            draw_yours()
            return
        yours.update(status="ready", ev=ev, arch_of=arch_of, others=others)
        show_result()  # the settings table gets its lines about your runs
        background_tasks.create(refresh_estimates(state.rec))

    def draw_yours() -> None:
        box = yours["box"]
        if box is None or box.is_deleted:
            return
        box.clear()
        with box:
            status = yours["status"]
            if status == "loading":
                ui.label(READING_LINE).classes("text-sm rulz-muted")
                return
            if status != "ready":
                if yours["message"]:
                    ui.label(yours["message"]).classes("text-sm rulz-muted")
                return
            ev = yours["ev"]
            if not ev.runs and ev.best is None:
                ui.label(NO_RUNS_LINE).classes("text-sm rulz-muted")
                if not ev.subject:
                    ui.label("Give a trigger word or a dataset folder: runs are only compared for one subject.") \
                        .classes("text-xs rulz-faint")
            n = ev.other_subject
            if n:
                ui.label(f"{n} run{'s' if n != 1 else ''} of this model {'are' if n != 1 else 'is'} of "
                         f"{'other subjects' if n != 1 else 'another subject'}; "
                         f"{'they are' if n != 1 else 'it is'} not compared.").classes("text-sm rulz-muted")
            if ev.best is not None:
                ui.label(f"Best: {ev.best.job or ev.best.id} ({ev.reason}).").classes("text-sm font-semibold")
            elif ev.runs:
                ui.label("None of your runs of this model and subject stands out yet.").classes("text-sm")
            for run in ev.runs[:YOUR_RUNS_SHOWN]:
                parts = [run.job or run.id]
                if run.mark:
                    parts.append(yourruns.MARK_WORD[run.mark])
                if run.comparisons:
                    parts.append(yourruns._votes_text(run))
                ui.label(parts[0] + (": " + ", ".join(parts[1:]) if len(parts) > 1 else "")).classes("text-sm")
            if len(ev.runs) > YOUR_RUNS_SHOWN:
                ui.label(f"and {len(ev.runs) - YOUR_RUNS_SHOWN} more").classes("text-xs rulz-muted")
            values = yourruns.recipe(ev)
            if values and (not applied or applied[-1]["kind"] != "recipe"):
                common.secondary_button("Use this run's recipe", "content_paste", lambda: ask_recipe(ev, values))
            draw_others()

    def draw_others() -> None:
        """Hints from your runs of other people, under Your runs: no job name outside the recipe picker."""
        pool, rec = yours["others"], state.rec
        if pool is None or rec is None:
            return
        found = otherpeople.hints(pool, rec.config())
        if not found:
            ui.label(otherpeople.missing_text(pool)).classes("text-sm rulz-muted")
            return
        ui.label(HINTS_TITLE).classes("text-sm font-semibold")
        ui.label(HINTS_RULE_LINE).classes("text-xs rulz-muted")
        for hint in found[:HINTS_SHOWN]:
            ui.label(otherpeople.line(hint)).classes("text-sm")
        if len(found) > HINTS_SHOWN:
            with ui.expansion(f"{len(found) - HINTS_SHOWN} more hints").classes("w-full text-sm"):
                for hint in found[HINTS_SHOWN:]:
                    ui.label(otherpeople.line(hint)).classes("text-sm")
        if skipped := otherpeople.skipped_text(pool):
            ui.label(skipped).classes("text-xs rulz-muted")
        runs = {run.id: run for run in otherpeople.recipe_runs(pool)}
        if not runs:
            return
        names: dict[str, str] = {}
        for ident, run in runs.items():
            name = run.job or run.id
            names[ident] = name if name not in names.values() else f"{name} ({ident})"
        chosen = yours["picked"] if yours["picked"] in names else next(iter(names))  # kept over redraws
        pick = ui.select(names, label="Good run of another person", value=chosen,
                         on_change=lambda e: yours.update(picked=e.value)).classes("w-full")
        ui.label("Takes the whole recipe of the chosen run. You can undo it.").classes("text-xs rulz-muted")
        common.secondary_button("Use this recipe", "content_paste", lambda: ask_other_recipe(runs.get(pick.value)))

    def check_recipe(trainer: Any, new_rec: Any) -> tuple[bool, str]:
        """The config the new recommendation exports (with the job name in the field, else the default one), checked
        by the trainer's own validation (bridge.validate) from a temporary file. Blocking: run it off the UI thread."""
        job = (job_in.value or "").strip()
        if common.job_name_problem(job):
            job = _default_job(state)
        return check_config(trainer, build_cfg(new_rec, job), header(new_rec))

    async def ask_recipe(ev: Any, values: dict) -> None:
        with export_card:  # the button's own section is redrawn (a dialog inside it would go with it)
            await recipe_dialog(ev, values)

    async def ask_other_recipe(run: Any) -> None:
        values = yourruns.recipe(None, run) if run is not None else {}
        if not values:
            return
        with export_card:
            await recipe_dialog(None, values, run, OTHER_RUN_LABEL)

    def change_lines(rec: Any, values: dict, defaults: set) -> None:
        with ui.column().classes("gap-0"):
            for key, new in values.items():
                old = rec.choices.get(key)
                tags = []
                if old is None:
                    text = f"{key}: (not set) -> {yourruns.fmt_value(new)}"
                elif yourruns.same_value(old.value, new):
                    text = f"{key}: {yourruns.fmt_value(new)}"
                    tags.append("same")
                else:
                    text = f"{key}: {yourruns.fmt_value(old.value)} -> {yourruns.fmt_value(new)}"
                if key in defaults:
                    tags.append("default")
                ui.label(text + (f" ({', '.join(tags)})" if tags else "")).classes("text-sm rulz-mono")

    async def change_dialog(title: str, yes: str, body: Callable[[], None], make: Callable[[], Any]) -> Any:
        """Show what would change and, on yes, check it with the trainer. Returns (the new recommendation, a note when
        it could not be checked) or None."""
        busy = {"on": False}
        with common.named_dialog(title) as dialog, ui.card().classes("rulz-card gap-3 p-4"):
            dialogs.append(dialog)
            ui.label(title).classes("rz-dialog-title")
            body()
            if common.get_trainer() is None:
                ui.label(RECIPE_UNCHECKED_LINE).classes("text-sm rulz-muted")
            checking = ui.label(RECIPE_CHECKING_LINE).classes("text-sm rulz-muted")
            checking.set_visibility(False)
            problem = ui.label("").classes("text-sm rz-warn")
            problem.set_visibility(False)

            def show_problem(text: str) -> None:
                if not problem.is_deleted:
                    problem.set_text(text)
                    problem.set_visibility(True)

            async def use() -> None:
                if busy["on"]:
                    return
                try:
                    new_rec = make()
                except ValueError as e:
                    show_problem(str(e))
                    return
                trainer = common.get_trainer()
                if trainer is None:
                    dialog.submit((new_rec, RECIPE_NOT_CHECKED))  # nothing to check with: used, the status says so
                    return
                busy["on"] = True
                use_btn.disable()
                problem.set_visibility(False)
                checking.set_visibility(True)
                try:
                    ok, msg = await common.io(check_recipe, trainer, new_rec)
                except Exception as e:  # noqa: BLE001 - the check never ran: not a refusal
                    ok, msg = False, f"Could not start the check: {type(e).__name__}: {e}"
                finally:
                    busy["on"] = False
                    if not dialog.is_deleted:
                        use_btn.enable()
                        checking.set_visibility(False)
                if dialog.is_deleted:
                    return
                if not ok and check_did_not_run(msg):
                    first = (str(msg or "").strip().splitlines() or [""])[0]
                    dialog.submit((new_rec, RECIPE_COULD_NOT_CHECK.format(reason=_plain_error(first).rstrip("."))))
                    return
                if not ok:
                    show_problem(RECIPE_REFUSED + _plain_error(msg))
                    return
                dialog.submit((new_rec, ""))

            with ui.row().classes("w-full justify-end gap-2"):
                common.secondary_button("Cancel", on_click=lambda: dialog.submit(None)).props("autofocus")
                use_btn = common.secondary_button(yes, on_click=use)
        return await common.answer_of(dialog)

    def use_change(rec: Any, result: Any, label: str, kind: str) -> None:
        if result is None:
            return
        new_rec, unchecked = result  # unchecked: "" when the trainer accepted it, else the status line's note
        if state.rec is not rec:
            ui.notify("The recommendation changed meanwhile: nothing was applied.", type="warning")
            return
        apply_change(rec, new_rec, label, unchecked, kind)

    async def recipe_dialog(ev: Any, values: dict, run: Any = None, label: str = "") -> None:
        """The recipe of ev.best, or of `run` of another person: `label`, then its job name on screen only."""
        rec = state.rec
        source = run or (ev.best if ev is not None else None)
        if rec is None or source is None:
            ui.notify("Press Recommend again: the model or dataset changed.", type="warning")
            return
        job = source.job or source.id
        if label:
            job = f"{label} ({job})"
        defaults = yourruns.recipe_defaults(ev, source)

        def body() -> None:
            if label:
                ui.label(OTHER_RECIPE_LINE).classes("text-sm")
            change_lines(rec, values, defaults)
            ui.label("Steps, save and probe intervals, batch size and datasets stay as recommended.") \
                .classes("text-sm rulz-muted")
            if defaults:
                ui.label(RECIPE_DEFAULT_LINE).classes("text-sm rulz-muted")

        result = await change_dialog(f"Use the recipe of {job}?", "Use recipe", body,
                                     lambda: yourruns.apply_recipe(rec, values, source, *([label] if label else [])))
        # "other": the button for your own best run stays while another person's recipe is in use
        use_change(rec, result, f"Using the recipe of {job}.", "other" if label else "recipe")

    async def ask_side(rec: Any, key: str, side: str, new: dict) -> None:
        with export_card:  # the clicked button's section is redrawn, and a dialog inside it would go with it
            if state.rec is not rec:
                ui.notify("Press Recommend again: the model or dataset changed.", type="warning")
                return

            def body() -> None:
                change_lines(rec, new, set())
                ui.label("Only these settings change; everything else stays as it is.").classes("text-sm rulz-muted")

            result = await change_dialog(f"Use the {side} side?", "Use this side", body,
                                         lambda: races.apply_side(rec, new, key, side))
            use_change(rec, result, f"Using the {side} side of your race of {key}.", "side")

    async def do_recommend() -> None:
        if knowledge is None or not state.model_id or state.model_id not in models:
            ui.notify("No knowledge for this model: the knowledge base is not loaded.", type="warning")
            return
        if state.scan is not None and common.parse_folders(folders_box.value) != state.folders:
            ui.notify("The dataset folders changed: press Scan folders first.", type="warning")
            return
        if state.scan is None:
            ui.notify("No dataset scanned: the recommendation uses defaults for the dataset size.", type="info")
        rec_btn.disable()
        scan_btn.disable()  # a scan started now would change the dataset under this recommendation
        started = newest["n"]
        picked = person["pick"]
        who = {"folders": [str(f) for f in common.parse_folders(folders_box.value)],
               "trigger": (trigger_in.value or "").strip(), "model": state.model_id,
               "variant": variant_select.value or "", "goal": goal.value, "focus": focus.value, "target": target.value,
               "vram_gb": vram.value, "base_config": base_cfg.value or ""}
        # before any await: a history answer for the recommendation shown until now is dropped from here on
        begin_yours()
        draw_yours()
        try:
            goals = collect_goals()
            state.goals = goals
            mid = state.model_id
            rec = await common.io(recommend.recommend, knowledge, mid, state.scan, goals)
            remember_goals()
            remember_variant(mid, goals.variant)
        except Exception as e:  # noqa: BLE001
            ui.notify(f"Could not recommend: {e}", type="negative")
            if started == newest["n"] and state.rec is not None:
                # the old recommendation stays: read its runs again (its answer was dropped above)
                background_tasks.create(load_yours(begin_yours()))
            return
        finally:
            if not scanning["on"]:  # a person picked meanwhile is being scanned: the scan turns them on again
                rec_btn.enable()
                scan_btn.enable()
        if started != newest["n"]:
            return  # the model or the dataset changed meanwhile: this result is for the old one
        state.rec = rec
        applied.clear()
        state.focus = "rec"
        out.show("")  # the last export's result was about the recommendation before
        mine_yours = begin_yours()  # the section starts with "Reading your runs..."
        if (job_in.value or "").strip() in ("", auto_job["name"]):
            auto_job["name"] = _default_job(state)
            job_in.set_value(auto_job["name"])
        export_card.set_visibility(True)
        promote_rec(False)  # one red button per view: it moves to Save YAML
        common.promote(save_btn, True)
        trainer = common.get_trainer()
        trainer_line.set_text(f"RulZ AI Trainer: {trainer.root} (version {trainer.version or '?'})" if trainer else
                              "RulZ AI Trainer not found. Set its folder in Settings to validate and queue.")
        show_instances()
        show_result()
        state.changed()
        background_tasks.create(refresh_estimates(rec))
        background_tasks.create(load_yours(mine_yours))
        background_tasks.create(load_races())
        if who["folders"]:
            background_tasks.create(save_person(who, picked))

    rec_btn.on_click(do_recommend)

    # ------------------------------------------------------------------ export actions
    def build_cfg(rec: Any, job: str) -> dict:
        base = None
        if state.goals and state.goals.base_config:
            base = export.load_trainer_config(state.goals.base_config)
        return export.build_config(rec, job, base)

    def header(rec: Any) -> str:
        trainer = common.get_trainer()
        m = models.get(rec.model_id)
        text = common.export_header(m.name if m else rec.model_id, trainer.version if trainer else None)
        copied = [(k, getattr(c, "run_job", "")) for k, c in rec.choices.items() if c.origin == yourruns.YOUR_RUN]
        if copied:
            job = " ".join(str(copied[0][1] or "").split())
            text += f"\nValues from your run{' ' + job if job else ''}: {', '.join(k for k, _ in copied)}"
        other = [k for k, c in rec.choices.items() if c.origin == yourruns.OTHER_RUN]
        if other:  # no job name: the file belongs to this person and travels with them
            text += f"\nValues from {OTHER_RUN_LABEL}: {', '.join(other)}"
        from_race = [k for k, c in rec.choices.items() if isinstance(c, races.RaceChoice)]
        if from_race:
            text += f"\nValues from your race: {', '.join(from_race)}"
        return text

    def save_yaml(rec: Any, job: str, path: Path, overwrite: bool) -> Path:
        # job was checked by act(); it is passed in so a later edit of the field cannot change the path
        return export.write(build_cfg(rec, job), path, header(rec), overwrite=overwrite)

    def export_path(job: str) -> Path:
        return common.export_dir() / f"{job}.yaml"

    async def export_one(kind: str, job: str, write: Callable[[Path, bool], Path], still: Callable[[], bool] | None = None,
                         vast_folders: list[Path] | None = None, validate_vast: bool = False,
                         approved: set[str] | None = None,
                         own: dict[str, tuple[int, int] | None] | None = None) -> tuple[str, bool | None, str, bool]:
        """Write one config the way Save does (never replacing a file without asking) and, for validate / local / vast,
        hand it to the trainer. Returns (the text to show, ok); never raises. still(): false once the page changed (it
        is asked after the write and before each trainer call: then nothing more is done). vast_folders: the datasets
        to copy for the vast.ai queue (default: the page's). validate_vast: validate the file before the vast.ai queue.
        approved: see common.queue_vast. own: used instead of the page's record of the files it wrote. The third item is
        the job name (the queue's, when it renamed the run), the fourth is True when queueing failed but the run may be
        queued all the same."""
        class _PageChanged(Exception):
            pass

        def guarded(p: Path, overwrite: bool) -> Path:
            # asked again right before the file is written (after any Replace dialog): a page that changed meanwhile
            # writes nothing
            if still is not None and not still():
                raise _PageChanged()
            return write(p, overwrite)

        sent = False  # the queue was called
        try:
            path = await common.io(export_path, job)
            try:
                path = await common.write_config(guarded, path, written if own is None else own)
            except _PageChanged:
                return PAGE_CHANGED_LINE, None, job, False
            if path is None:
                return "Not saved: the existing file was kept.", None, job, False
            if still is not None and not still():
                return PAGE_CHANGED_LINE, False, job, False
            trainer = common.get_trainer()
            if kind == "save":
                return f"Saved {path}\nLoad it in the RulZ AI Trainer WebUI with 'Config file' -> Load.", True, job, False
            if trainer is None:
                return (f"Saved {path}\nRulZ AI Trainer not found: set its folder in Settings to "
                        "validate or queue."), False, job, False
            if kind == "validate":
                result = await common.io(bridge.validate, trainer, path)
            elif kind == "local":
                sent = True
                result = await common.io(bridge.queue_local, trainer, path, "RulZ AI Trainer Optimizer")
            else:
                folders = list(vast_folders) if vast_folders is not None else \
                    list(state.scan.folders) if state.scan else common.parse_folders(folders_box.value)
                if not folders:
                    return ("Scan the dataset folders first: the vast.ai queue copies them to the instance.", False, job,
                            False)
                if validate_vast:  # the fleet tool does not validate: a bad race would only fail on the rented machine
                    ok, msg = await common.io(bridge.validate, trainer, path)
                    if not ok:
                        return (f"{path}\n{msg}\nNot queued: RulZ AI Trainer does not accept this config.", False, job,
                                False)
                    if still is not None and not still():
                        return PAGE_CHANGED_LINE, False, job, False
                sent = True
                result = await common.queue_vast(trainer, path, job, folders, still, approved)
            ok, msg = result
            return (f"{path}\n{msg}", ok, getattr(result, "job", None) or job,
                    bool(getattr(result, "unclear", False)))
        except Exception as e:  # noqa: BLE001
            return f"Failed: {e}", False, job, sent

    async def act(kind: str) -> None:
        rec = state.rec
        if rec is None:
            ui.notify("Press Recommend again: the model or dataset changed.", type="warning")
            return
        job = (job_in.value or "").strip()
        problem = common.job_name_problem(job)
        if problem:
            ui.notify(problem, type="warning")
            return
        if export_lock["n"]:  # a click already on its way while another export runs: one at a time
            ui.notify("An export is still running.", type="warning")
            return
        hold_buttons()
        picked = person["pick"]
        try:
            text, ok, _job, _unclear = await export_one(kind, job, lambda p, overwrite: save_yaml(rec, job, p, overwrite),
                                              still=lambda: state.rec is rec)
            if picked != person["pick"]:
                written.clear()
                say_switched(ok)
            elif state.rec is rec:
                out.show(text, ok)
            else:  # a line under another recommendation would read as if it were about that one
                written.clear()
                ui.notify(text, type="positive" if ok else "warning", multi_line=True)
        finally:
            release_buttons()

    export_lock: dict[str, Any] = {"n": 0, "held": []}  # exports in flight; the buttons they switched off

    def hold_buttons() -> None:
        """An export starts: the page's export buttons and every "Race these" button go off until the last one ends."""
        export_lock["n"] += 1
        if export_lock["n"] == 1:
            race_btns = [e for e in result_box.descendants() if isinstance(e, ui.button) and e.text == "Race these"]
            held = [b for b in (save_btn, val_btn, q_local, q_vast, *race_btns) if b.enabled]
            for b in held:
                b.disable()
            export_lock["held"] = held

    def release_buttons() -> None:
        export_lock["n"] = max(0, export_lock["n"] - 1)
        if export_lock["n"] == 0:
            for b in export_lock["held"]:
                if not b.is_deleted:
                    b.enable()
            export_lock["held"] = []

    async def open_trainer() -> None:
        await common.start_webui(webui_btn, out)

    save_btn.on_click(lambda: act("save"))
    val_btn.on_click(lambda: act("validate"))
    q_local.on_click(lambda: act("local"))
    q_vast.on_click(lambda: act("vast"))
    webui_btn.on_click(open_trainer)

    # ------------------------------------------------------------------ race these
    async def ask_race(rec: Any, key: str) -> None:
        with export_card:  # the clicked button's section is redrawn when the run history arrives, and the dialog with it
            await race_dialog(rec, key)

    async def race_dialog(rec: Any, key: str) -> None:
        """The "Race these" dialog of a disputed setting: pick the sides, see the rows, the cost and the notes, then
        save the race config or hand it to the trainer by the page's own Save / Validate / Queue paths."""
        if state.rec is not rec:
            ui.notify("Press Recommend again: the model or dataset changed.", type="warning")
            return
        if export_lock["n"]:
            ui.notify("An export is still running: wait for it to finish.", type="warning")
            return
        sides = race.sides_of(knowledge, rec.model_id, key)
        current = rec.choices.get(key)
        page_gen = newest["n"]
        folders = list(state.scan.folders) if state.scan else common.parse_folders(folders_box.value)
        flow = {"gen": 0, "plan": None}
        side_boxes: dict[str, Any] = {}
        buttons: list[Any] = []

        def side_rows() -> dict[str, tuple[dict | None, str]]:
            """For each side its row (the keys it changes) or the reason it cannot be raced. Blocking."""
            found: dict[str, tuple[dict | None, str]] = {}
            for side in sides:
                try:
                    found[side.name] = (race.race_rows(knowledge, rec, key, [side.name], twin=False)[1], "")
                except ValueError as e:
                    found[side.name] = (None, str(e))
                except Exception as e:  # noqa: BLE001
                    found[side.name] = (None, f"{type(e).__name__}: {e}")
            return found

        def make_plan(job: str, picked: list[str], twin: bool) -> dict:
            """The rows, the race config (and its second-seed copy), the notes and the estimates. Blocking. Raises
            ValueError with the plain reason when there is nothing to race."""
            problem = common.job_name_problem(job)
            if problem:
                raise ValueError("Fix the job name in the Export section first. " + problem)
            race_job = f"{job}_race_{key}"
            problem = common.job_name_problem(race_job)
            if problem:
                raise ValueError(problem)
            rows = race.race_rows(knowledge, rec, key, picked, twin)
            cfg = build_cfg(rec, race_job)
            first, notes = race.race_config(cfg, rows)
            second, _ = race.race_config(cfg, rows, seed=race.second_seed(first.get("seed", trainer_keys.DEFAULTS.get("seed"))))
            second["job_name"] = race_job + "_s2"
            total = race.race_cost(rows, first["steps"])
            seeds = [first.get("seed", trainer_keys.DEFAULTS.get("seed")), second["seed"]]
            both_notes = [n for n in notes if not n.startswith((f"{len(rows)} rows x ", "One seed is not enough"))]
            both_notes.append(f"{len(rows)} rows x {first['steps']} steps x 2 seeds = {2 * total} training steps.")
            both_notes.append(f"Seeds {seeds[0]} and {seeds[1]}: trust a row only if it is ahead (or behind) on both.")
            set_keys = {s.name: list(s.set) for s in sides}
            sent = {"model": rec.model_id, "subject": subject_for(rec), "key": key,
                    "current": race._effective(rec.config(), key), "rows": first["race_configs"],
                    "sides": {r["name"]: races.side_values(cfg, r, set_keys[r["name"]]) for r in rows
                              if r["name"] in set_keys},
                    "steps": first["steps"], "folders": race.dataset_folders(first)}
            arch, _steps, resolution, batch, name = estimate_inputs(rec)
            try:
                est = estimate_both(arch, total, resolution, batch, name, yours["arch_of"])
                both_est = estimate_both(arch, 2 * total, resolution, batch, name, yours["arch_of"])
                est_failed = ""
            except Exception as e:  # noqa: BLE001
                est, both_est, est_failed = (None, None), (None, None), f"Could not estimate the time: {e}"
            names = [str(r["name"]) for r in rows]
            return {"rows": rows, "names": names, "cfg": first, "second": second, "notes": notes, "steps": first["steps"],
                    "total": total, "est": est, "est_failed": est_failed, "job": race_job, "folders": folders,
                    "seeds": seeds, "entry": sent, "sent_ok": set(), "both_notes": both_notes, "both_est": both_est,
                    "header": header(rec) + f"\nRace of {key}: {', '.join(names)}"}

        with common.named_dialog(f"Race these: {key}") as dialog, \
                ui.card().classes("rulz-card gap-3 p-4").style("width: 720px; max-width: 92vw"):
            dialogs.append(dialog)
            ui.label(f"Race these: {key}").classes("rz-dialog-title")
            ui.label(f"The recommendation uses {key} = {common.fmt_value(current.value) if current else '?'} (the "
                     "current row). Each side below trains as its own row on the same images and the same noise, and "
                     "the likeness probes say which one is ahead.").classes("text-sm rulz-muted")
            sides_box = ui.column().classes("w-full gap-2")
            with sides_box:
                ui.label("Working out the rows...").classes("text-sm rulz-muted")
            twin_cb = ui.checkbox("Add a twin row (the noise ruler)", value=True)
            ui.label(RACE_TWIN_LINE).classes("text-xs rulz-muted")
            second_cb = ui.checkbox(RACE_SECOND_LINE, value=False)
            plan_box = ui.column().classes("w-full gap-1")
            ui.label(RACE_WEAK_LINE).classes("text-sm")
            with ui.row().classes("w-full justify-end gap-2 flex-wrap rz-dialog-foot"):
                common.secondary_button("Cancel", on_click=lambda: dialog.submit(None)).props("autofocus")
                for kind, text, icon in (("save", "Save race config", "save"), ("validate", "Validate", "rule"),
                                         ("local", "Queue locally", "playlist_add"),
                                         ("vast", "Queue on vast.ai", "cloud_upload")):
                    btn = common.primary_button(text, icon) if kind == "save" else common.secondary_button(text, icon)
                    btn.on_click(lambda kind=kind: choose(kind))
                    btn.disable()
                    buttons.append(btn)

        def choose(kind: str) -> None:
            plan = flow["plan"]
            if plan is None:
                return
            dialog.submit((kind, plan, bool(second_cb.value)))

        async def refresh() -> None:
            flow["gen"] += 1
            mine = flow["gen"]
            flow["plan"] = None
            for btn in buttons:
                btn.disable()
            plan_box.clear()
            with plan_box:
                ui.label("Working out the cost...").classes("text-sm rulz-muted")
            picked = [name for name, box in side_boxes.items() if box.value]
            job = (job_in.value or "").strip()
            problem, plan = "", None
            try:
                plan = await common.io(make_plan, job, picked, bool(twin_cb.value))
            except ValueError as e:
                problem = str(e)
            except Exception as e:  # noqa: BLE001
                problem = f"Could not set up the race: {type(e).__name__}: {e}"
            if mine != flow["gen"] or dialog.is_deleted:
                return  # the sides changed while this was worked out
            if plan is None:
                plan_box.clear()
                with plan_box, ui.row().classes("items-start gap-2 no-wrap"):
                    ui.icon("warning").classes("rz-warn")
                    ui.label(problem).classes("text-sm rz-warn min-w-0")
                return
            flow["plan"] = plan
            draw_plan()
            for btn in buttons:
                btn.enable()

        def draw_plan() -> None:
            plan, both = flow["plan"], bool(second_cb.value)
            if plan is None:
                return  # being worked out: it is drawn with the box's value when it arrives
            plan_box.clear()
            with plan_box:
                ui.label("Rows: " + ", ".join(plan["names"]) + f". Job name: {plan['job']}.").classes("text-sm")
                for note in plan["both_notes" if both else "notes"]:
                    ui.label(note).classes("text-sm rulz-muted")
                ui.label(RACE_COST_LINE).classes("text-sm")
                local, vast = plan["both_est" if both else "est"]
                if plan["est_failed"]:
                    ui.label(plan["est_failed"]).classes("text-xs rulz-muted")
                for where, est in (("This PC", local), ("vast.ai", vast)):
                    if est is not None:
                        ui.label(f"{where}: {est.text}").classes("text-xs rulz-muted")
                ui.label(RACE_NOT_COUNTED_LINE).classes("text-xs rulz-faint")

        def schedule() -> None:
            # at once, before the new plan is worked out: a click on Save must not send the plan of the old boxes
            flow["gen"] += 1
            flow["plan"] = None
            for btn in buttons:
                btn.disable()
            background_tasks.create(refresh())

        async def setup() -> None:
            try:
                info = await common.io(side_rows)
            except Exception as e:  # noqa: BLE001
                info = {side.name: (None, f"{type(e).__name__}: {e}") for side in sides}
            if dialog.is_deleted:
                return
            sides_box.clear()
            with sides_box:
                for side in sides:
                    row, why_not = info.get(side.name, (None, "Not checked."))
                    with ui.column().classes("w-full gap-0"):
                        box = ui.checkbox(side.name, value=row is not None)
                        if row is None:
                            box.disable()
                        else:
                            box.on_value_change(lambda _: schedule())
                        side_boxes[side.name] = box
                        ui.label(side.why).classes("text-xs rulz-muted")
                        if row is not None:
                            changes = ", ".join(f"{k_} = {common.fmt_value(v)}" for k_, v in row.items() if k_ != "name")
                            ui.label(f"Changes: {changes}").classes("text-xs rulz-mono")
                        else:
                            ui.label(why_not).classes("text-xs rz-warn")
            await refresh()

        twin_cb.on_value_change(lambda _: schedule())
        second_cb.on_value_change(lambda _: draw_plan())  # the same rows and files: only the cost shown changes
        background_tasks.create(setup())
        try:
            result = await common.answer_of(dialog)
        finally:
            flow["gen"] += 1
        if result is None:
            return
        kind, plan, with_second = result
        if state.rec is not rec or newest["n"] != page_gen:
            ui.notify("The recommendation changed meanwhile: nothing was saved.", type="warning")
            return
        await run_race_export(kind, plan, with_second, lambda: state.rec is rec and newest["n"] == page_gen)

    async def run_race_export(kind: str, plan: dict, with_second: bool, still: Callable[[], bool]) -> None:
        """Save the race config (and the second seed's) the way Save does, then Validate / Queue it when asked: a queue
        queues both seeds, the second only after the first worked. still() turns false when the recommendation or the
        page changed: nothing more is done then."""
        if export_lock["n"]:
            ui.notify("An export is still running: wait for it to finish.", type="warning")
            return
        queueing = kind in ("local", "vast")
        mine = (str(races.races_path()), plan["job"])
        if queueing and mine in _unclear_races:
            if not await common.confirm(MAYBE_QUEUED_LINE, QUEUE_AGAIN_BUTTON):
                return
            if export_lock["n"] or not still():
                return
        hold_buttons()
        picked = person["pick"]
        entry_key = None
        try:
            seed1, seed2 = plan["seeds"]
            text, ok, job1, unclear = await race_one(kind, plan, plan["cfg"], still)
            first_ok = ok is True
            queued = queueing and first_ok
            if queueing:
                (_unclear_races.add if unclear else _unclear_races.discard)(mine)
                if unclear:
                    text += "\n" + MAYBE_QUEUED_LINE
            seeds = {str(seed1): {"job": job1, "queued": queued}}
            second = plan["second"]
            if with_second:
                seeds[str(seed2)] = {"job": second["job_name"], "queued": False}
            entry = {**plan["entry"], "seeds": seeds}
            config2, problem = None, ""
            if queued:
                # this race is queued anew: older second seeds of it are no longer offered
                folders = entry["folders"]
                for old in [i for i, item in pending.items()
                            if races.same_race(plan["job"], folders, item["name"], item["raced"])]:
                    del pending[old]
                draw_pending()
                if with_second:
                    config2 = str(await common.io(export_path, second["job_name"]))
                    entry.update(race_job=plan["job"], queue=kind, config2=config2,
                                 config2_sha=races.fingerprint(second))
                # recorded before the second seed: a restart in between must not lead to queueing the first again
                try:
                    await common.io(races.dismiss_job, plan["job"], folders)
                    entry_key = await common.io(races.record, entry)
                    _busy_seeds.add(entry_key)
                except Exception as e:  # noqa: BLE001 - the race itself is queued
                    problem = f"\n\nThe race record could not be saved: {e}"
            missing, unclear2 = False, False  # missing: the first is queued, the second is not
            if with_second:
                text2, ok2, job2 = "", None, second["job_name"]
                if first_ok and still():
                    if entry_key:  # should the app stop while queueing, it may be queued
                        problem += await note_seed(entry_key, seed2, job2, False, True)
                    text2, ok2, job2, unclear2 = await race_one(kind if queueing else "save", plan, second, still)
                    if unclear2:
                        text2 += "\n" + MAYBE_QUEUED_LINE
                    if queueing and ok2 is True:
                        seeds[str(seed2)] = {"job": job2, "queued": True}
                    if entry_key:
                        problem += await note_seed(entry_key, seed2, job2, ok2 is True, unclear2)
                elif queued:  # keep its config, so it can still be queued after a restart
                    await race_one("save", plan, second, None)
                if queued:
                    missing = not seeds[str(seed2)]["queued"]
                    head = f"Seed {seed1} is queued. Seed {seed2} is not queued.\n\n" if missing else ""
                    text = f"{head}Seed {seed1}: {text}\n\nSeed {seed2}: {text2 or PAGE_CHANGED_LINE}"
                    ok = not missing
                elif text2:
                    text += "\n\nSecond-seed copy: " + text2
                    ok = ok2 if ok2 is not True else True
            if not queued and not still():
                text, ok = PAGE_CHANGED_LINE, False
            if kind == "save" and first_ok:
                try:
                    await common.io(races.record, entry)
                except Exception as e:  # noqa: BLE001 - the race itself is saved
                    problem = f"\n\nThe race record could not be saved: {e}"
            text += problem
            if missing:
                pending[entry_key or uuid.uuid4().hex] = {
                    "name": plan["job"], "key": entry_key, "kind": kind, "seeds": plan["seeds"], "second": second,
                    "config2": config2, "header": plan["header"], "folders": plan["folders"],
                    "raced": entry["folders"],  # as the config has them: resolved, without a folder inside another
                    "sent_ok": plan["sent_ok"], "unclear": unclear2}
                draw_pending()
            if picked != person["pick"] or not still():
                written.clear()  # as act() does: the second seed was saved after the page was reset
            if picked != person["pick"]:
                say_switched(ok)
                return
            out.show(text, ok)
            ui.notify(text.splitlines()[0], type="positive" if ok else "warning")
        finally:
            _busy_seeds.discard(entry_key)
            release_buttons()

    async def note_seed(key: str, seed: int, job: str, queued: bool, unclear: bool) -> str:
        """Note in races.json what became of a seed; the line to add when that fails."""
        try:
            await common.io(races.set_seed, key, seed, job, queued, unclear)
        except Exception as e:  # noqa: BLE001
            return f"\n\nThe race record could not be saved: {e}"
        return ""

    async def race_one(kind: str, plan: dict, cfg: dict, still: Callable[[], bool] | None) -> tuple:
        return await export_one(kind, cfg["job_name"],
                                lambda p, overwrite: export.write(cfg, p, plan["header"], overwrite=overwrite),
                                still, vast_folders=plan["folders"], validate_vast=True, approved=plan["sent_ok"])

    def may_show(item: dict) -> bool:
        """After a saved person was picked, only the second seeds of that dataset are shown."""
        return person["only"] is None or people.norm_set(item["folders"]) <= person["only"]

    def draw_pending(message: str = "") -> None:
        """The second seeds still to queue. Its own box: it stays when the model or the recommendation changes."""
        pending_box.clear()
        with pending_box:
            if message:
                ui.label(message).classes("text-sm rz-pre")
            hidden = sum(not may_show(item) for item in pending.values())
            if hidden:
                ui.label(HIDDEN_SEEDS_LINE.format(n=hidden)).classes("text-sm rulz-muted")
            shown = {ident: item for ident, item in pending.items() if may_show(item)}
            names = [item["name"] for item in shown.values()]
            for ident, item in shown.items():
                seed1, seed2 = item["seeds"]
                which = item["name"]
                if names.count(which) > 1:  # two people with one trigger word
                    which += f" ({', '.join(map(str, item['folders']))})"
                with ui.card().classes("rulz-card w-full gap-2 p-3.5"):
                    ui.label(f"Race {which}: seed {seed1} is queued, seed {seed2} is not.").classes("text-sm")
                    with ui.row().classes("gap-2"):
                        common.secondary_button(QUEUE_SECOND_BUTTON, "playlist_add",
                                                lambda ident=ident: queue_second(ident), small=True)
                        common.ghost_button("Dismiss", "close", lambda ident=ident: dismiss_second(ident), small=True)

    async def load_pending() -> None:
        """The second seeds races.json still holds, after a reload or a restart."""
        try:
            found = await common.io(races.pending_seconds)
        except Exception:  # noqa: BLE001 - the page works without it
            return
        added = False
        for key, (e, seed1, seed2, cfg) in found.items():
            if key in _busy_seeds or key in pending or any(
                    races.same_race(e["race_job"], e["folders"], item["name"], item["raced"])
                    for item in pending.values()):
                continue
            pending[key] = {"name": e["race_job"], "key": key, "kind": e["queue"], "seeds": [seed1, seed2],
                            "second": cfg, "config2": e["config2"], "header": None,
                            "sha": e["config2_sha"],
                            "folders": [Path(f) for f in e["folders"]], "raced": e["folders"], "sent_ok": set(),
                            "unclear": bool(e["seeds"][str(seed2)].get("unclear"))}
            added = True
        if added:
            draw_pending()

    async def dismiss_second(ident: str) -> None:
        with results_col:  # the clicked button is redrawn below
            item = pending.pop(ident, None)
            if item is None:
                return
            draw_pending()
            if item["key"]:
                try:
                    await common.io(races.dismiss, item["key"])
                except Exception as e:  # noqa: BLE001
                    ui.notify(f"The race record could not be saved: {e}", type="warning")

    async def queue_second(ident: str) -> None:
        with results_col:  # the clicked button is redrawn below
            if export_lock["n"]:
                ui.notify("An export is still running: wait for it to finish.", type="warning")
                return
            item = pending.get(ident)
            if item is None or ident in _busy_seeds:
                return
            _busy_seeds.add(ident)  # before any await: a second click queues nothing
            try:
                await queue_pending(ident, item)
            finally:
                _busy_seeds.discard(ident)

    async def queue_pending(ident: str, item: dict) -> None:
        key, seed2, second = item["key"], item["seeds"][1], item["second"]
        unclear = item["unclear"]
        if key:  # another tab may have queued or dismissed it
            saved = (await common.io(races.load)).get(key)
            if saved is not None:
                known = saved["seeds"].get(str(seed2)) or {}
                if known.get("queued") or saved.get("dismissed"):
                    pending.pop(ident, None)
                    draw_pending(SEED_HANDLED_LINE.format(seed=seed2))
                    return
                unclear = unclear or known.get("unclear", False)
        if unclear and not await common.confirm(MAYBE_QUEUED_LINE, QUEUE_AGAIN_BUTTON):
            return
        if export_lock["n"] or pending.get(ident) is not item:
            return

        def write(path: Path, overwrite: bool) -> Path:
            kept = Path(item["config2"]) if item["config2"] else None
            if kept is not None:
                saved_cfg = races.seed_config(kept, second["model_arch"], second["race_configs"], seed2,
                                              race.dataset_folders(second), item.get("sha"))
                if saved_cfg is not None and (item["header"] is None
                                              or races.fingerprint(saved_cfg) == races.fingerprint(second)):
                    return kept
            if item["header"] is None:
                raise ValueError(SEED_FILE_LINE)
            return export.write(second, path, item["header"], overwrite=overwrite)

        pending.pop(ident)
        draw_pending()
        hold_buttons()
        try:
            problem = await note_seed(key, seed2, second["job_name"], False, True) if key else ""
            text, ok, job2, unclear = await export_one(item["kind"], second["job_name"], write,
                                                       vast_folders=item["folders"], validate_vast=True,
                                                       approved=item["sent_ok"], own={})
            text = f"Seed {seed2}: {text}"
            if unclear:
                text += "\n" + MAYBE_QUEUED_LINE
            if key:
                problem += await note_seed(key, seed2, job2, ok is True, unclear)
            if ok is not True:
                item["unclear"] = unclear
                pending[ident] = item
            draw_pending(text + problem if may_show(item) else "")
            ui.notify(f"Seed {seed2} is queued." if ok is True else f"Seed {seed2} is not queued.",
                      type="positive" if ok is True else "warning")
        finally:
            release_buttons()

    background_tasks.create(load_pending())

    # ------------------------------------------------------------------ saved people, and "Ready to train?"
    def say_switched(ok: bool | None) -> None:
        ui.notify(SWITCHED_DONE_LINE if ok else SWITCHED_FAILED_LINE, type="info" if ok else "warning")

    async def save_person(who: dict, picked: int) -> None:
        try:
            key = await common.io(people.remember, who)
        except Exception as e:  # noqa: BLE001 - the recommendation is there all the same
            with results_col:
                ui.notify(f"This person could not be saved: {e}", type="warning")
            return
        await people_card.load()
        if picked == person["pick"] and people.norm_set(common.parse_folders(folders_box.value)) == \
                people.norm_set(who["folders"]) and (trigger_in.value or "").strip() == who["trigger"]:
            people_card.show(key)

    def look_at(folders: list[str]) -> tuple[list[str], frozenset]:
        """(the folders that are not there, the folders as typed and as they resolve). Blocking."""
        names = set(people.norm_set(folders))
        for f in folders:
            try:
                names.add(people.norm(Path(f).resolve()))
            except (OSError, RuntimeError):
                pass
        return _missing_folders([Path(f) for f in folders]), frozenset(names)

    async def pick_person(entry: dict) -> None:
        with results_col:  # a background task has no place of its own for the notices of the scan
            await fill_for(entry)

    async def fill_for(entry: dict) -> None:
        """Everything of the person shown until now goes first, then the fields are filled and the folders scanned."""
        person["pick"] += 1
        mine = person["pick"]
        scanning.update(gen=scanning["gen"] + 1, on=False)  # a scan still running is not for this page any more
        for dialog in dialogs:
            if not dialog.is_deleted:
                dialog.submit(None)
        dialogs.clear()
        reset_result()
        state.scan, state.folders, state.goals = None, [], None
        show_scan()
        refresh_captions()  # with no scan these two empty their boxes and drop a check still running
        refresh_check()
        out.show("")
        auto_job["name"] = ""
        job_in.set_value("")
        person["only"] = people.norm_set(entry["folders"])
        draw_pending()
        state.changed()
        scan_btn.enable()
        rec_btn.enable()
        scan_spinner.set_visibility(False)

        person["filling"] = True  # the fields change one by one: the picked name stays meanwhile
        said = []
        if entry["model"] in model_select.options:
            model_select.set_value(entry["model"])
            if entry["variant"] in variant_select.options:
                variant_select.set_value(entry["variant"])
            else:
                variant_select.set_value(None)  # nothing of the person shown before stays
                if entry["variant"]:
                    said.append(f"The saved variant {entry['variant']} is not in the knowledge base any more: check "
                                "the variant.")
        else:
            said.append(f"The saved model {entry['model']} is not in the knowledge base any more: pick the model.")
        goal.set_value(entry["goal"])
        focus.set_value(entry["focus"])
        target.set_value(entry["target"])
        folders_box.set_value("\n".join(entry["folders"]))
        trigger_in.set_value(entry["trigger"])
        vram.set_value(entry["vram_gb"])
        base_cfg.set_value(entry["base_config"])
        person["filling"] = False
        people_card.say(" ".join(said))
        try:
            missing, names = await common.io(look_at, entry["folders"])
        except Exception:  # noqa: BLE001 - the scan says what is wrong
            missing, names = [], person["only"]
        if mine != person["pick"]:
            return
        person["only"] = names
        draw_pending()
        if missing:
            said.append("This folder no longer exists: " + ", ".join(missing) + ".")
            people_card.say(" ".join(said))
            ready["draw"]()
            return
        await do_scan()

    def draw_ready() -> None:
        if state.scan is None and state.rec is None and not scanning["on"]:
            ready_card.draw(None)
            return
        typed = common.parse_folders(folders_box.value)
        changed = state.scan is not None and typed != state.folders
        scan_state = readiness.RUNNING if scanning["on"] else readiness.NOT_RUN if state.scan is None \
            else readiness.OUT_OF_DATE if changed else readiness.DONE
        rec = state.rec
        rec_state = readiness.NOT_RUN if rec is None else \
            readiness.OUT_OF_DATE if changed or collect_goals() != rec.goals else readiness.DONE
        view = checks["view"]
        sc = state.scan
        trigger = (trigger_in.value or "").strip() or _trigger_from(state.folders)
        ready_card.draw(readiness.assess(
            knowledge=knowledge, model_id=state.model_id or "", scan=sc, scan_state=scan_state, trigger=trigger,
            vram_gb=vram.value, rec=rec, rec_state=rec_state,
            caption_state=captions["state"] if sc is not None else readiness.NOT_RUN,
            caption_issues=captions["issues"], caption_warning=captions["warning"],
            trainer_checks=view.states() if view is not None and sc is not None else []))

    def inputs_changed() -> None:
        if not person["filling"]:
            people_card.follow(common.parse_folders(folders_box.value), trigger_in.value or "")
        draw_ready()

    ready["draw"] = draw_ready
    for field in (folders_box, trigger_in):
        field.on_value_change(lambda _: inputs_changed())
    for field in (vram, goal, focus, target, base_cfg, variant_select, model_select):
        field.on_value_change(lambda _: draw_ready())
    background_tasks.create(people_card.load())


def _one_of(value: Any, others: tuple[str, ...], default: str) -> str:
    """A remembered choice, or the default when the settings file holds something that is no option any more."""
    return value if value in others else default


def _default_job(state: AppState) -> str:
    base = (state.goals.trigger if state.goals and state.goals.trigger else None) or "lora"
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{base}_{state.rec.model_id if state.rec else 'run'}")
