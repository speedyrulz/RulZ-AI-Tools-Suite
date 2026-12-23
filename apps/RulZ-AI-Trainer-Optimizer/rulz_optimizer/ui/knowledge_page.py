"""Knowledge tab: browse the knowledge base per model, read-only."""

from __future__ import annotations

from datetime import date
from typing import Any

from nicegui import ui

from .. import gaps as gaps_mod
from . import common
from .common import AppState


# The chips of the gap counts, in order: (gap kind, word, icon). The words follow the confidence chips.
GAP_CHIPS = (("guess", "Guess", "help_outline"), ("reported", "Reported", "chat_bubble_outline"),
             ("disputed", "Disputed", "report_problem"), ("old_source", "Old sources", "schedule"),
             ("open_question", "Open questions", "help_outline"))
# The look of each count chip: the matching confidence chip's colours, a plain one for the rest.
GAP_CHIP_LOOK = {"guess": "GUESS", "reported": "REP", "disputed": "DISP", "old_source": "DOC", "open_question": "GUESS"}
# The plain headings above the gap lines, by kind
GAP_HEADINGS = {"guess": "Guesses", "reported": "Only reported", "disputed": "Disputed",
                "old_source": "Old sources", "no_measured": "Nothing measured", "open_question": "Open questions"}


def setting_rows(k: Any, model_id: str, settings_map: dict) -> list[tuple[str, str, str, str, str]]:
    from .. import knowledge as kmod

    rows = []
    for key, s in settings_map.items():
        srcs = []
        for sid in s.sources:
            try:
                srcs.append(kmod.source_text(k, model_id, sid))
            except Exception:  # noqa: BLE001
                srcs.append(sid)
        value = common.fmt_value(s.value) + (f" ({s.op})" if s.op else "")
        rows.append((key, value, s.why or "", s.confidence, "; ".join(srcs)))
    return rows


def build(state: AppState) -> None:
    knowledge, kerr = common.get_knowledge()
    if knowledge is None:
        with common.section("Knowledge", "menu_book"):
            common.banner(kerr or "Knowledge base not found.", "warning", "info")
            ui.label("The knowledge base is the knowledge/ folder next to this app (general.yaml and "
                     "models/<arch>.yaml).").classes("text-sm rulz-muted")
        return

    head: dict[str, Any] = {}
    toc: list[tuple[str, str]] = []  # (anchor, title) of the sections shown now, for "On this page"

    def build_head() -> None:
        from .new.frame import head as page_head
        head["title"], head["line"], _actions = page_head("Knowledge", "")
        show_head()

    def show_head() -> None:
        from .new.frame import set_line
        if "title" not in head or head["title"].is_deleted:
            return
        m = knowledge.models.get(pick.value) if "pick" in head else None
        head["title"].set_text(m.name if m else "Knowledge")
        set_line(head["line"], f"{m.kind} · updated {m.updated} · read-only" if m else "Read-only")

    def anchor(key: str, title: str) -> str:
        name = f"rz-k-{key}"
        toc.append((name, title))
        return name

    common.new_part(state, build_head)
    page_start = len(ui.context.slot.children)  # what this tab builds from here on goes beside "On this page"

    problems = common.knowledge_problems()
    if problems:
        with common.section("Problems in the knowledge base", "report_problem",
                            f"{len(problems)} found when it was loaded. Recommendations still work; fix the files."):
            for problem in problems:
                with ui.row().classes("items-start gap-2 no-wrap"):
                    ui.icon("warning").classes("rz-warn")
                    ui.label(problem).classes("text-sm rz-warn")

    with common.section("Knowledge base", "menu_book",
                        "Read-only. What the recommendation is built from, with its confidence and sources."):
        options = {mid: f"{m.name} ({mid})" for mid, m in knowledge.models.items()}
        pick = ui.select(options, value=next(iter(options), None), label="Model") \
            .props("outlined dense").classes("w-full max-w-xl")
        head["pick"] = pick
        legend = ui.row().classes("gap-3 items-center")
        with legend:
            for conf in common.CONF_HELP:
                common.conf_chip(conf)
            ui.label("Hover a chip for what it means.").classes("text-xs rulz-muted")
    box = ui.column().classes("w-full gap-3")

    def show() -> None:
        box.clear()
        toc.clear()
        show_head()
        m = knowledge.models.get(pick.value)
        if m is None:
            show_toc()
            return
        with box:
            with common.section(f"{m.name}", "memory", f"{m.kind} | updated {m.updated}",
                                anchor=anchor("model", m.name)):
                ui.label(m.summary or "").classes("text-sm")
                if m.model_preset or m.model_path:
                    ui.label(f"Model preset: {m.model_preset or '-'} | model path: {m.model_path or '-'}") \
                        .classes("text-xs rulz-muted rulz-mono")
            if m.facts:
                with common.section("Facts", "fact_check", anchor=anchor("facts", "Facts")):
                    for f in m.facts:
                        with ui.row().classes("items-start gap-2 no-wrap"):
                            common.conf_chip(f.get("confidence"))
                            ui.label(f.get("text", "")).classes("text-sm")
            if m.base:
                with common.section("Character starting recipe", "tune",
                                    anchor=anchor("recipe", "Character starting recipe")):
                    common.settings_table(setting_rows(knowledge, m.id, m.base))
            if m.steps:
                with common.section("Steps", "format_list_numbered", anchor=anchor("steps", "Steps")):
                    ui.label(", ".join(f"{k}: {v}" for k, v in m.steps.items()
                                       if k not in ("why", "confidence", "sources"))).classes("text-sm rulz-mono")
                    if m.steps.get("why"):
                        with ui.row().classes("items-center gap-2"):
                            common.conf_chip(m.steps.get("confidence"))
                            ui.label(str(m.steps["why"])).classes("text-sm")
            if m.adjust:
                with common.section("Adjustments by dataset and goal", "rule",
                                    anchor=anchor("adjust", "Adjustments by dataset and goal")):
                    for rule in m.adjust:
                        with ui.column().classes("gap-1 w-full"):
                            ui.label(f"{rule.id}: when {rule.when}").classes("text-sm font-semibold")
                            if rule.note:
                                ui.label(rule.note).classes("text-xs rulz-muted")
                            common.settings_table(setting_rows(knowledge, m.id, rule.set))
            if m.evaluate:
                with common.section("How to evaluate", "visibility", anchor=anchor("evaluate", "How to evaluate")):
                    for key, val in m.evaluate.items():
                        if isinstance(val, list):
                            ui.label(f"{key}:").classes("text-sm font-semibold")
                            for v in val:
                                ui.label(f"- {v}").classes("text-sm")
                        else:
                            ui.label(f"{key}: {val}").classes("text-sm")
            flaws = list(m.flaws) + list(knowledge.general_flaws)
            if flaws:
                with common.section("Known flaws and fixes", "build_circle",
                                    anchor=anchor("flaws", "Known flaws and fixes")):
                    for fl in flaws:
                        sym = knowledge.symptoms.get(fl.symptom)
                        ui.label(sym.label if sym else fl.symptom).classes("text-sm font-semibold")
                        if fl.causes:
                            ui.label("Causes: " + ", ".join(fl.causes)).classes("text-xs rulz-muted")
                        for fix in fl.fixes:
                            parts = [f"{k} {s.op or '='} {common.fmt_value(s.value)}" for k, s in (fix.set or {}).items()]
                            with ui.row().classes("items-start gap-2 no-wrap"):
                                common.conf_chip(fix.confidence)
                                ui.label("; ".join(parts + ([fix.action] if fix.action else []))
                                         + (f"  ({fix.why})" if fix.why else "")).classes("text-sm")
            if m.open_questions:
                with common.section("Open questions", "help_outline", "Nobody has settled these.",
                                    anchor=anchor("open", "Open questions")):
                    for q in m.open_questions:
                        ui.label(f"- {q}").classes("text-sm")
            with common.section("Sources", "link", anchor=anchor("sources", "Sources")):
                for sid, src in m.sources.items():
                    ui.label(f"{sid}: {src.get('kind', '')} | {src.get('where', '')} | {src.get('date', '')}"
                             + (f" | {src.get('people')} people" if src.get("people") else "")
                             + (f" | {src.get('url')}" if src.get("url") else "")).classes("text-xs rulz-muted")
        show_toc()

    # ------------------------------------------------------------------ where the knowledge is thin
    with common.section("Where the knowledge is thin", "troubleshoot",
                        "What is still a guess, only reported, disputed, old or open, so a test run can aim at it.",
                        anchor="rz-k-thin"):
        gaps_box = ui.column().classes("w-full gap-2")
        overview_box = ui.column().classes("w-full gap-2")

    def show_gaps() -> None:
        gaps_box.clear()
        if pick.value not in knowledge.models:
            return
        mg = gaps_mod.model_gaps(knowledge, pick.value, date.today())
        with gaps_box:
            ui.label(f"{mg.name}: {mg.settings} settings looked at, {mg.measured} measured.").classes("text-sm")
            with ui.row().classes("gap-2 items-center"):
                for kind, label, icon in GAP_CHIPS:
                    with ui.element("span").classes("rz-conf " + GAP_CHIP_LOOK[kind]):
                        ui.icon(icon)
                        ui.label(f"{label} {mg.counts.get(kind, 0)}")
            if not mg.gaps:
                ui.label("No gaps found for this model.").classes("text-sm rulz-muted")
            for kind, heading in GAP_HEADINGS.items():
                items = [g for g in mg.gaps if g.kind == kind]
                if not items:
                    continue
                ui.label(heading).classes("text-sm font-semibold")
                for g in items:
                    ui.label(f"- {g.text}").classes("text-sm")

    def show_overview() -> None:
        overview_box.clear()
        with overview_box:
            ui.label("All models").classes("text-sm font-semibold")
            with ui.element("table").classes("rz-set-table"):
                with ui.element("thead"):
                    with ui.element("tr"):
                        for head in ("Model", "Guess", "Reported", "Disputed", "Measured", "Newest source"):
                            with ui.element("th"):
                                ui.label(head)
                with ui.element("tbody"):
                    for mg in gaps_mod.all_gaps(knowledge, date.today()):
                        cells = (mg.name, mg.counts.get("guess", 0), mg.counts.get("reported", 0),
                                 mg.counts.get("disputed", 0), mg.measured, mg.newest_source or "none")
                        with ui.element("tr"):
                            for cell in cells:
                                with ui.element("td"):
                                    ui.label(str(cell))

    show_overview()

    rules = knowledge.general.get("dataset_rules") or []
    if rules:
        with common.section("Dataset rules", "photo_library",
                            "Informational: advice on the dataset itself. The recommendation does not change settings for these.",
                            anchor="rz-k-rules"):
            for rule in rules:
                with ui.column().classes("gap-0 w-full"):
                    ui.label(str(rule.get("id", "")).replace("_", " ").capitalize()).classes("text-sm font-semibold")
                    ui.label(str(rule.get("text", ""))).classes("text-sm")

    # the new look: this tab's sections in a column, with "On this page" beside them on wide windows
    toc_box: dict[str, Any] = {}

    def build_toc() -> None:
        toc_box["box"] = ui.element("nav").classes("rz-toc w-full").props('aria-label="On this page"')
        show_toc()

    def show_toc() -> None:
        box_el = toc_box.get("box")
        if box_el is None or box_el.is_deleted:
            return
        box_el.clear()
        with box_el:
            ui.label("On this page").classes("rz-rail-label")
            extra = [("rz-k-thin", "Where the knowledge is thin")] + ([("rz-k-rules", "Dataset rules")] if rules else [])
            for name, title in [*toc, *extra]:
                link = ui.label(title).classes("rz-toc-link cursor-pointer").props("role=link tabindex=0")
                link.on("click", lambda _=None, n=name: common.scroll_to(n))
                link.on("keydown.enter", lambda _=None, n=name: common.scroll_to(n))

    built = list(ui.context.slot.children)[page_start:]
    grid = ui.element("div").classes("rz-know-grid w-full nicegui-column gap-3")
    with grid:
        main = ui.column().classes("w-full gap-3 min-w-0")
        common.new_part(state, build_toc, "rz-toc-col w-full")
    for el in built:
        el.move(main)

    pick.on_value_change(lambda _: (show(), show_gaps()))
    show()
    show_gaps()
