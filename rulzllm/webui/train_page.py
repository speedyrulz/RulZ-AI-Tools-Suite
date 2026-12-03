"""Train page: model, LoRA, training and memory settings, the fit planner, and **Start training**.

The form is the same one the Data page edits (`state.form`). Every start validates the config with
`rulzllm.config.from_dict` first and shows a refusal next to the field it names. Starting writes
`<output root>/<run name>/config.yaml` and runs `python -m rulzllm.train config.yaml --job-dir <run folder>`.

The fit planner has two parts:
- **Estimate fit**: `python -m rulzllm.fitplan <cfg>`, no weights and no GPU, shown as an estimate;
- **Check fit on the GPU**: `python -m rulzllm.train <cfg> --fit-check --out fit.json`, which loads the model and runs
  one real step on the longest sample (nothing is saved), shown as measured, with the advice it returns.
"""
from __future__ import annotations

import time
from typing import Any

from nicegui import run, ui

from . import runconfig, state
from .data_page import show_problem
from .frame import frame, notify_error, notify_ok
from .jobs import (check_dir, job_name_error, job_taken, safe_job_name, suggest_free_name, tail_lines)
from .theme import button
from .widgets import bound_fields, card, folder_input, page_title

DATA_FIELDS = {"sources", "max_tokens", "long_sessions", "held_out_every", "held_out_ids", "text_window",
               "text_overlap"}
FIT_LOG_LINES = 10
PLAN_CAPTION = "An estimate; Check fit on the GPU measures it."


# ------------------------------------------------------------------------------------------------------------------
# What the planner and the fit check say (pure helpers: tests call these)
# ------------------------------------------------------------------------------------------------------------------

def fmt_gib(v: Any, digits: int = 1) -> str:
    try:
        return f"{float(v):.{digits}f}"
    except (TypeError, ValueError):
        return "-"


def memory_text(used: Any, limit: Any = None, *, unit: str = "GiB") -> str:
    """"12.6 of 14.8 GiB" (memory as numbers against the limit); just "12.6 GiB" without a limit, "-" without a
    number."""
    if used is None:
        return "-"
    base = fmt_gib(used)
    if base == "-":
        return "-"
    if limit is None or fmt_gib(limit) == "-":
        return f"{base} {unit}"
    return f"{base} of {fmt_gib(limit)} {unit}"


def humanize(key: str) -> str:
    text = str(key).replace("_gb", "").replace("_", " ").strip()
    return text[:1].upper() + text[1:]


def flatten_pairs(data: Any, prefix: str = "") -> list[tuple[str, str]]:
    """`(label, text)` rows for a nested JSON value, for the fit planner's output whose exact keys are the trainer's:
    keys ending in `_gb` are shown as GiB, floats rounded, lists joined, nested objects flattened one level at a time."""
    rows: list[tuple[str, str]] = []
    if isinstance(data, dict):
        for k, v in data.items():
            label = f"{prefix}{humanize(k)}"
            if isinstance(v, dict):
                rows += flatten_pairs(v, f"{label}: ")
            elif v is None:
                continue
            elif isinstance(v, bool):
                rows.append((label, "yes" if v else "no"))
            elif isinstance(v, (int, float)):
                rows.append((label, memory_text(v) if str(k).endswith("_gb") else
                             (f"{v:,}" if isinstance(v, int) else f"{v:.3g}")))
            elif isinstance(v, (list, tuple)):
                rows.append((label, ", ".join(str(x) for x in v)))
            else:
                rows.append((label, str(v)))
    return rows


def advice_lines(advice: Any) -> list[str]:
    """The advice a fit check returns, as lines (it may be a string or a list)."""
    if not advice:
        return []
    if isinstance(advice, str):
        return [advice]
    if isinstance(advice, dict):
        return [f"{humanize(k)}: {v}" for k, v in advice.items() if v]
    return [str(a) for a in advice if a]


def fit_summary(fit: dict | None) -> dict[str, Any] | None:
    """What the fit check measured, ready to show: the verdict, memory as numbers against the limit, speed, advice."""
    if not isinstance(fit, dict):
        return None
    limit = fit.get("vram_limit_gb")
    if limit is None:
        limit = fit.get("capacity_gb")
    peak = fit.get("peak_gb")
    reserved = fit.get("peak_reserved_gb")
    sec = fit.get("seconds_per_step")
    tokens = fit.get("tokens")
    speed = None
    try:
        if sec and tokens:
            speed = float(tokens) / float(sec)
    except (TypeError, ValueError, ZeroDivisionError):
        speed = None
    oom = fit.get("oom")
    oom_text = (f"Ran out of GPU memory during {oom.get('phase') or 'the step'}: {oom.get('error') or ''}".strip()
                if isinstance(oom, dict) else None)
    return {
        "error": str(fit.get("error")) if fit.get("ok") is False and fit.get("error") else None, "oom": oom_text,
        "fits": fit.get("fits"), "card": fit.get("card"),
        "allocated": memory_text(peak, limit), "reserved": memory_text(reserved, limit) if reserved is not None else None,
        "free": memory_text(fit.get("free_gb")) if fit.get("free_gb") is not None else None,
        "kept": fit.get("kept_blocks"), "seconds": sec, "tokens": tokens, "tokens_per_s": speed,
        "advice": advice_lines(fit.get("advice")),
    }


def _plan_rows(plan: dict) -> list[tuple[str, str]]:
    """The rows of `rulzllm.fitplan`'s estimate (model, settings, budget, one row per base format, the cards)."""
    rows: list[tuple[str, str]] = []
    bits = [str(plan[k]) for k in ("family",) if plan.get(k)]
    if plan.get("layers"):
        bits.append(f"{plan['layers']} layers")
    if plan.get("hidden"):
        bits.append(f"hidden {plan['hidden']}")
    if plan.get("params_b_text") is not None:
        bits.append(f"{plan['params_b_text']}B parameters")
    if bits:
        rows.append(("Model", ", ".join(bits)))
    if plan.get("base_format") or plan.get("max_tokens"):
        rows.append(("Settings", f"{plan.get('base_format', '?')}, up to {plan.get('max_tokens', '?'):,} tokens"
                     if isinstance(plan.get("max_tokens"), int) else str(plan.get("base_format"))))
    if plan.get("budget_gb") is not None:
        rows.append(("Memory budget", f"{fmt_gib(plan['budget_gb'], 2)} GiB" + (f" ({plan['budget_source']})"
                                                                              if plan.get("budget_source") else "")))
    for fmt, f in (plan.get("per_format") or {}).items():
        if isinstance(f, dict):
            rows.append((str(fmt), f"weights {fmt_gib(f.get('weights_gb'))} GiB, peak about "
                                   f"{fmt_gib(f.get('peak_gb_estimate'))} GiB allocated "
                                   f"({fmt_gib(f.get('card_gb_estimate'))} GiB on the card), "
                                   f"{fmt_gib(f.get('pinned_ram_gb'))} GiB pinned RAM: "
                                   + ("fits" if f.get("fits_one_card") else "does not fit")))
    for c in plan.get("cards") or []:
        if isinstance(c, dict):
            fits = [k for k, v in (c.get("fits") or {}).items() if v]
            rows.append((f"Card {c.get('index', '?')}", f"{c.get('name', '')}, {fmt_gib(c.get('free_gb'))} of "
                                                        f"{fmt_gib(c.get('total_gb'))} GiB free; fits: "
                                                        f"{', '.join(fits) if fits else 'none'}"))
    if plan.get("confidence"):
        rows.append(("Confidence", str(plan["confidence"])))
    return rows


def plan_summary(plan: dict | None, base_format: str | None = None) -> dict[str, Any] | None:
    """The fit planner's estimate, ready to show: a verdict for the run's base format when the plan says, label/value
    rows, the suggestion and the warnings. The page always labels it an estimate."""
    if not isinstance(plan, dict):
        return None
    if plan.get("ok") is False:
        return {"fits": None, "rows": [("The estimate could not be made", str(plan.get("error") or "unknown error"))],
                "suggestion": None, "advice": []}
    per = plan.get("per_format") if isinstance(plan.get("per_format"), dict) else None
    if per is not None:
        fmt = base_format or plan.get("base_format")
        fits = per.get(fmt, {}).get("fits_one_card") if isinstance(per.get(fmt), dict) else None
        rows = _plan_rows(plan)
    else:  # a plan of another shape: show what it holds
        fits = plan.get("fits")
        rows = flatten_pairs({k: v for k, v in plan.items() if k not in {"advice", "suggestion", "fits", "label"}})
    sug = plan.get("suggestion")
    suggestion: str | None = None  # one plain sentence: "Suggestion: int8 at 16,384 tokens (the config fits as it is)"
    if isinstance(sug, dict):
        reason = f" ({sug['reason']})" if sug.get("reason") else ""
        if sug.get("base_format") and sug.get("max_tokens"):
            suggestion = f"Suggestion: {sug['base_format']} at {int(sug['max_tokens']):,} tokens{reason}"
        elif reason:
            suggestion = f"Suggestion: {sug['reason']}"
    elif sug:
        suggestion = f"Suggestion: {sug}"
    return {"fits": fits, "rows": rows, "suggestion": suggestion, "caption": PLAN_CAPTION,
            "advice": advice_lines(plan.get("advice")) + advice_lines(plan.get("warnings"))}


# ------------------------------------------------------------------------------------------------------------------
# The page
# ------------------------------------------------------------------------------------------------------------------

def _verdict_row(fits: Any, yes: str = "Fits", no: str = "Does not fit") -> None:
    if fits is None:
        return
    with ui.row().classes("rz-status items-center gap-1 no-wrap " + ("ok" if fits else "danger")):
        ui.icon("check_circle" if fits else "error").classes("text-base")
        ui.label(yes if fits else no)


def render_fit(box: ui.element, summary: dict | None) -> None:
    box.clear()
    if summary is None:
        return
    with box:
        if summary.get("error"):
            ui.label(f"The fit check could not run: {summary['error']}").classes("text-sm rz-err")
        _verdict_row(summary["fits"])
        if summary.get("oom"):
            ui.label(summary["oom"]).classes("text-sm")
        with ui.row().classes("w-full gap-3"):
            for label, value in (("Peak allocated", summary["allocated"]), ("Peak reserved", summary["reserved"]),
                                 ("Card free", summary["free"]), ("Layers kept", summary["kept"]),
                                 ("Seconds per step", None if summary["seconds"] is None else
                                  f"{float(summary['seconds']):.1f}"),
                                 ("Tokens per second", None if summary["tokens_per_s"] is None else
                                  f"{summary['tokens_per_s']:.0f}")):
                if value is not None and value != "":
                    with ui.column().classes("rz-metric gap-0"):
                        ui.label(label).classes("k")
                        ui.label(str(value)).classes("v")
        if summary.get("card"):
            ui.label(f"Card: {summary['card']}").classes("rz-hint")
        for line in summary["advice"]:
            ui.label(line).classes("text-sm")


def render_plan(box: ui.element, summary: dict | None) -> None:
    box.clear()
    if summary is None:
        return
    with box:
        _verdict_row(summary["fits"], "Estimated to fit", "Estimated not to fit")
        for label, value in summary["rows"]:
            ui.label(f"{label}: {value}").classes("text-sm rz-num")
        if summary["suggestion"]:
            ui.label(summary["suggestion"]).classes("text-sm")
        for line in summary["advice"]:
            ui.label(line).classes("text-sm")
        if summary.get("caption"):
            ui.label(summary["caption"]).classes("rz-hint")


def build() -> None:
    st = state.get()
    form = st.form
    form["output_root"] = str(st.output_root())
    if not str(form.get("name") or "").strip():
        form["name"] = suggest_free_name(st.output_root(), "run-" + time.strftime("%Y%m%d"))
    registry: dict[str, ui.element] = {}
    with frame("train"):
        page_title("Train", "Set up the LoRA, check that it fits the card, then start.")
        text, number, select, switch = bound_fields(form, lambda: preview(), registry)

        with card("Run", "label"):
            text("Run name", "name", "A folder of this name is made in the output folder. Letters, digits, dot, dash, "
                                     "underscore.", mono=True)
            where = ui.label("").classes("rz-hint rulz-mono")
            ui.label("The output folder is set on the Settings page.").classes("rz-hint")
            gpu_label = ui.label("").classes("text-sm")

        with card("Model", "psychology"):
            model = folder_input("Model", form.get("model_path", ""), title="Choose the model folder",
                                 hint="A Hugging Face repo id (Qwen/Qwen3-8B) or a folder with config.json and "
                                      "the weights.")
            model.on_value_change(lambda e: form.__setitem__("model_path", e.value))
            registry["model_path"] = model
            with ui.row().classes("w-full gap-3 items-start"):
                with ui.column().classes("w-96"):
                    select("Base weights", "base_format", runconfig.BASE_FORMAT_CHOICES,
                           "The frozen base; int8 and 4 bit are prepared once on the CPU and cached.")
                with ui.column().classes("w-96"):
                    text("Revision (optional)", "model_revision", "Pin a Hugging Face commit.", mono=True)
            ui.label("The data and its length are set on the Data page.").classes("rz-hint")

        with card("LoRA", "tune"):
            with ui.row().classes("w-full gap-3 items-start"):
                with ui.column().classes("w-40"):
                    number("Rank", "rank", minimum=1, integer=True)
                with ui.column().classes("w-40"):
                    number("Alpha", "alpha", minimum=0.1)
                with ui.column().classes("w-64"):
                    select("Layers", "targets", runconfig.TARGET_CHOICES)
            target_list = text("Module names", "target_list", "Suffixes such as q_proj, v_proj, separated by commas.",
                               mono=True)
            target_list.bind_visibility_from(form, "targets", backward=lambda v: v == "custom")
            text("Leave out (optional)", "exclude", "Module names to skip, separated by commas.", mono=True)
            switch("rsLoRA (alpha divided by the square root of the rank)", "rslora")

        with card("Training", "model_training"):
            with ui.row().classes("w-full gap-3 items-start"):
                for label, key, kw in (("Epochs", "epochs", {"minimum": 0.01}),
                                       ("Maximum steps (optional)", "max_steps", {"minimum": 1, "integer": True}),
                                       ("Tokens per step", "tokens_per_step", {"minimum": 1, "integer": True}),
                                       ("Learning rate", "lr", {"minimum": 0}),
                                       ("Warmup steps", "warmup_steps", {"minimum": 0, "integer": True})):
                    with ui.column().classes("w-48"):
                        number(label, key, **kw)
            with ui.row().classes("w-full gap-3 items-start"):
                with ui.column().classes("w-48"):
                    select("Schedule", "schedule", runconfig.SCHEDULE_CHOICES)
                with ui.column().classes("w-48"):
                    number("Seed", "seed", integer=True)
                with ui.column().classes("w-48"):
                    number("Held-out loss every (steps)", "eval_every", minimum=0, integer=True)
                with ui.column().classes("w-48"):
                    number("Save every (steps)", "save_every", minimum=0, integer=True)
            with ui.expansion("More", icon="more_horiz").classes("w-full"):
                with ui.row().classes("w-full gap-3 items-start"):
                    with ui.column().classes("w-48"):
                        number("Weight decay", "weight_decay", minimum=0)
                    with ui.column().classes("w-48"):
                        number("Gradient clip", "max_grad_norm", minimum=0)
                    with ui.column().classes("w-48"):
                        number("Checkpoints kept", "keep_checkpoints", minimum=1, integer=True)

        with card("Memory", "memory"):
            with ui.row().classes("w-full gap-3 items-start"):
                with ui.column().classes("w-64"):
                    number("Memory limit (GiB)", "vram_limit_gb", minimum=2, hint="Empty: what the card has free.")
                with ui.column().classes("w-56"):
                    number("MLP tile (tokens)", "tile_mlp", minimum=0, integer=True, hint="0 turns tiling off.")
                with ui.column().classes("w-56"):
                    number("Block swap (layers)", "block_swap", minimum=0, integer=True,
                           hint="Layers whose frozen weights wait in RAM.")
            ui.label(runconfig.VRAM_LIMIT_NOTE).classes("rz-hint")
            with ui.row().classes("w-full gap-3 items-center"):
                switch("Activation offload (checkpointed layer inputs wait in RAM)", "activation_offload")
            with ui.row().classes("w-full gap-3 items-start"):
                with ui.column().classes("w-64"):
                    select("Layers that keep activations", "keep_blocks", {"auto": "Auto (measured before step 1)",
                                                                           "n": "A fixed number"})
                keep_n = ui.number("Number of layers", value=form.get("keep_blocks_n", 0), min=0, precision=0,
                                   on_change=lambda e: form.__setitem__("keep_blocks_n", e.value)) \
                    .props("outlined dense").classes("w-48 rz-num")
                keep_n.bind_visibility_from(form, "keep_blocks", backward=lambda v: v == "n")
            with ui.expansion("Loss", icon="functions").classes("w-full"):
                with ui.row().classes("w-full gap-3 items-start"):
                    with ui.column().classes("w-64"):
                        select("Loss kernel", "loss", runconfig.LOSS_CHOICES)
                    with ui.column().classes("w-48"):
                        number("Loss chunk (tokens)", "ce_chunk", minimum=1, integer=True)

        with card("Export", "inventory_2", "Runs at the end of training. The PEFT folder is always written."):
            switch("Also write the GGUF adapter (for LLM Suite and llama.cpp)", "export_gguf")
            switch("Check the GGUF adapter against llama.cpp (needs a lot of RAM: about 32 GB for an 8B model)",
                   "logits_check")

        with card("Does it fit?", "straighten", "An estimate first (instant, nothing loaded), then a real check on the "
                                                 "GPU (loads the model, runs one step on the longest sample, saves "
                                                 "nothing)."):
            with ui.row().classes("items-center gap-3"):
                plan_btn = button("Estimate fit", icon="calculate")
                fit_btn = button("Check fit on the GPU", icon="speed")
            fit_status = ui.label("").classes("text-sm")
            fit_log_box = ui.element("div").classes("rz-well w-full").style("max-height: 180px; overflow: auto")
            with fit_log_box:
                fit_log = ui.label("")
            fit_log_box.set_visibility(False)
            ui.label("Estimate").classes("rz-card-title")
            plan_box = ui.column().classes("w-full gap-1")
            ui.label("Measured on the GPU").classes("rz-card-title")
            fit_box = ui.column().classes("w-full gap-1")

        with card("Start", "play_circle"):
            start_btn = button("Start training", icon="play_arrow", kind="primary", large=True)
            ui.label("Writes config.yaml into the run folder and starts the trainer. Only one training, fit check or "
                     "export runs at a time.").classes("rz-hint")

        # ---------------------------------------------------------------------------------------------------------
        def preview() -> None:
            name = safe_job_name(str(form.get("name") or ""))
            where.set_text(f"Run folder: {st.output_root() / name}")

        def problem_note(problem: runconfig.ConfigProblem) -> runconfig.ConfigProblem:
            if problem.field in DATA_FIELDS:
                return runconfig.ConfigProblem(problem.message + " (set on the Data page)", problem.field)
            return problem

        def run_config(work, *, for_training: bool = False):
            """(yaml text, problem) for a check in `work`, or for the run itself."""
            form["output_root"] = str(st.output_root())
            return runconfig.check_config_text(form, work, llama_cpp_dir=st.settings.effective_llama_cpp_dir())

        def start_training() -> None:
            name = str(form.get("name") or "").strip()
            err = job_name_error(name)
            if err:
                show_problem(runconfig.ConfigProblem(err, "name"), registry)
                return
            job_dir = st.output_root() / name
            if job_taken(st.output_root(), name):
                free = suggest_free_name(st.output_root(), name)
                show_problem(runconfig.ConfigProblem(f"The run folder {job_dir} already holds a run. "
                                                     f"Use another name, for example {free}.", "name"), registry)
                form["name"] = free
                return
            res = runconfig.build(form, job_dir, llama_cpp_dir=st.settings.effective_llama_cpp_dir())
            if res.problem is not None:
                show_problem(problem_note(res.problem), registry)
                return
            show_problem(None, registry)
            try:
                st.jobs.start(job_dir, runconfig.to_yaml(res.raw))
            except Exception as e:  # noqa: BLE001
                notify_error(e)
                return
            st.monitor_job = str(job_dir)
            notify_ok("Training started.")
            ui.navigate.to("/monitor")

        start_btn.on_click(start_training)

        def start_plan() -> None:
            work = check_dir(st.output_root(), "plan")
            text_yaml, problem = run_config(work)
            if problem is not None:
                show_problem(problem_note(problem), registry)
                return
            show_problem(None, registry)
            try:
                st.plan.start(work, text_yaml)
            except Exception as e:  # noqa: BLE001
                notify_error(e)
                return
            plan_box.clear()
            refresh()

        def start_fit() -> None:
            work = check_dir(st.output_root(), "fit")
            text_yaml, problem = run_config(work)
            if problem is not None:
                show_problem(problem_note(problem), registry)
                return
            show_problem(None, registry)
            try:
                st.fit.start(work, text_yaml)
            except Exception as e:  # noqa: BLE001
                notify_error(e)
                return
            fit_box.clear()
            refresh()

        plan_btn.on_click(start_plan)
        fit_btn.on_click(start_fit)
        shown: dict[str, Any] = {}

        def refresh() -> None:
            plan_running, fit_running = st.plan.is_running(), st.fit.is_running()
            plan_btn.set_enabled(not plan_running)
            fit_btn.set_enabled(not fit_running and not st.jobs.is_running() and not st.export.is_running())
            start_btn.set_enabled(not st.jobs.is_running() and not fit_running and not st.export.is_running())
            messages = []
            if plan_running:
                messages.append("Estimating...")
            if fit_running:
                messages.append("Loading the model and running one step on the GPU...")
            fit_status.set_text(" ".join(messages))
            fit_log_box.set_visibility(fit_running)
            if fit_running:
                fit_log.set_text(st.fit.tail(FIT_LOG_LINES))
            for key, job, render, summarize in (("plan", st.plan, render_plan, lambda r: plan_summary(r, form.get("base_format"))),
                                                ("fit", st.fit, render_fit, fit_summary)):
                work = job.current_job_dir()
                if work is None or job.is_running():
                    continue
                result = job.result()
                sig = (str(work), repr(result)[:200])
                if shown.get(key) == sig:
                    continue
                shown[key] = sig
                box = plan_box if key == "plan" else fit_box
                if result is None:
                    box.clear()
                    last = tail_lines(work / job.log_name, FIT_LOG_LINES)
                    if last:
                        with box:
                            ui.label(f"The {job.kind} did not give a result.").classes("text-sm")
                            ui.label(last).classes("rz-well rulz-mono text-sm w-full").style("white-space: pre-wrap")
                else:
                    render(box, summarize(result))

        async def load_gpu() -> None:
            gpu = await run.io_bound(st.get_gpu)
            gpu_label.set_text("GPU: " + state.gpu_text(gpu))

        preview()
        refresh()
        ui.timer(1.0, refresh)
        ui.timer(0.1, load_gpu, once=True)
