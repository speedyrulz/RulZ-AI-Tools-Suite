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

import json
import time
from pathlib import Path
from typing import Any

from nicegui import run, ui

from rulzllm import config as rcfg
from rulzllm import keep, starting

from . import presets, queue_view, runconfig, start_view, state
from .data_page import show_problem, step_shape_lines, step_shape_of
from .frame import choose, confirm, frame, notify_error, notify_ok
from .jobs import (check_dir, job_name_error, job_taken, safe_job_name, suggest_free_name, tail_lines)
from .theme import button, named
from .widgets import bound_fields, card, file_input, folder_input, page_title, set_hint

DATA_FIELDS = {"sources", "max_tokens", "long_sessions", "held_out_every", "held_out_ids", "text_window",
               "text_overlap", "drop_duplicates", "held_out_stable"}
FIT_LOG_LINES = 10
TWO_CARD_MODES = ("two_copies", "split", "train_helper")
PLAN_CAPTION = "An estimate; Check fit on the GPU measures it."
TASKSCORES_BUSY = "LLM Suite is using the graphics cards. This run may run out of memory, or slow both down."


def parse_inline_probes(text: str) -> list[dict[str, Any]]:
    """Parse lines from the inline probe editor: each non-empty line is either a JSON object with `prompt` or
    `messages`, or a plain prompt string turned into `{"id": "p<N>", "prompt": <line>}` (N = its place, or the next
    number no other row uses). Two rows with the same id are an error: the trainer would drop the second."""
    rows: list[dict[str, Any]] = []
    # not splitlines(): pasted text may hold a raw U+2028, U+2029 or U+0085, which that would cut in two
    lines = (text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")
    ids: set[str] = set()  # as text, as rulzllm.evals.probes compares them
    for line_no, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line:
            continue
        if line.startswith("{"):
            try:
                obj = json.loads(line)
            except ValueError as e:
                raise ValueError(f"Line {line_no} is not valid JSON: {e}") from None
            if not isinstance(obj, dict) or (not obj.get("prompt") and not obj.get("messages")):
                raise ValueError(f"Line {line_no} must be a JSON object with 'prompt' or 'messages'.")
            if obj.get("id"):
                if str(obj["id"]) in ids:
                    raise ValueError(f"Line {line_no} uses the id {str(obj['id'])!r} of an earlier line.")
                ids.add(str(obj["id"]))
            rows.append(obj)
        else:
            rows.append({"id": "", "prompt": line})
    for place, row in enumerate(rows, start=1):  # after the ids given in the text, so none of them is used twice
        if not row.get("id"):
            while f"p{place}" in ids:
                place += 1
            row["id"] = f"p{place}"
            ids.add(row["id"])
    return rows


def probes_body(probes: list[dict[str, Any]]) -> bytes:
    """The bytes of a probes JSONL file. ValueError for a prompt with half of an emoji ("\\ud83d"), which UTF-8 cannot
    hold."""
    try:
        return "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in probes).encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError("A prompt holds a broken character (half of an emoji). Remove it and save again.") from None


def probes_save_path(output_root: str | Path, run_name: str, body: bytes) -> Path:
    """Where the inline probe editor writes its JSONL file: `<output_root>/_probes/<run>-<8 hex of the content's
    sha256>.jsonl` (outside the run folder, so it never marks it as non-empty before Start training checks
    `job_taken`). The name follows the content: a file another run (or an earlier save) uses is never overwritten, and
    the same text gives the same file."""
    import hashlib

    folder = Path(output_root) / "_probes"
    digest = hashlib.sha256(body).hexdigest()
    for n in (8, 16, 64):  # a clash of 8 hex digits with other content is as good as impossible; widen if it happens
        path = folder / f"{safe_job_name(run_name)}-{digest[:n]}.jsonl"
        if not path.exists() or path.read_bytes() == body:
            return path
    return path


def write_probes_file(path: str | Path, probes: list[dict[str, Any]]) -> Path:
    """Write `probes` as UTF-8 JSONL to `path`, unless a file of the same content is already there; a file with other
    content is never replaced (FileExistsError)."""
    dest = Path(path)
    body = probes_body(probes)
    if dest.exists():
        if dest.read_bytes() == body:
            return dest
        raise FileExistsError(f"{dest} already holds other probes")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(body)
    return dest


def two_card_problem(mode: Any, n_cards: int, loaded: bool) -> runconfig.ConfigProblem | None:
    """A saved two-card mode (Two copies, Split model, Train + helper) cannot start when the card list has been read and
    shows fewer than two cards (as the mode picker already says). While the list is still loading, or was never read,
    nothing is refused: the trainer's own check says it."""
    if loaded and mode in TWO_CARD_MODES and n_cards < 2:
        seen = "no card" if n_cards == 0 else "one card"
        return runconfig.ConfigProblem(
            f"{runconfig.GPU_MODE_CHOICES.get(str(mode), mode)} needs two GPUs; this PC shows {seen}. Pick One card.",
            "gpu_mode")
    return None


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


def card_label(card: dict | None, pos: int | None = None) -> str:
    """"GPU 1" for a per-card row of status.json, fit.json or plan.json: the nvidia-smi `index` when the row has one,
    else the number in `device` ("cuda:1"), else (a CPU test run: index null, device "cpu") "Card 2" from the row's
    position `pos`, else the device text."""
    card = card or {}
    if isinstance(card.get("index"), int) and not isinstance(card.get("index"), bool):
        return f"GPU {card['index']}"
    dev = card.get("device")
    if isinstance(dev, int) and not isinstance(dev, bool):
        return f"GPU {dev}"
    text = str(dev or "")
    digits = text.rsplit(":", 1)[-1]
    if digits.isdigit():
        return f"GPU {digits}"
    return f"Card {pos + 1}" if pos is not None else (text or "GPU")


def mode_name(mode: Any) -> str:
    return runconfig.GPU_MODE_CHOICES.get(str(mode), "") if mode else ""


def mode_choices_state(n_cards: int, loaded: bool = True) -> tuple[dict[str, str], set[str], str]:
    """The mode picker's labels, the modes that cannot be picked, and the plain reason. Fewer than two cards visible
    (once the cards have been looked up) disables Two copies and Split model."""
    labels = dict(runconfig.GPU_MODE_CHOICES)
    if not loaded or n_cards >= 2:
        return labels, set(), ""
    for key in TWO_CARD_MODES:
        labels[key] += " (needs two cards)"
    seen = "no card" if n_cards == 0 else "one card"
    return labels, set(TWO_CARD_MODES), f"Two copies, Split model and Train + helper need two GPUs; this PC shows {seen}."


def picker_options(cards: list[dict[str, Any]], wanted: list[Any], loaded: bool = True) -> dict[int, str]:
    """The card pickers' options: every card with its free memory, plus any card the form names that nvidia-smi did
    not list (so a config from another PC still shows its choice instead of failing)."""
    options = {int(c["index"]): state.card_option_text(c) for c in cards if isinstance(c.get("index"), int)}
    for w in wanted:
        if isinstance(w, int) and not isinstance(w, bool) and w not in options:
            options[w] = f"GPU {w} (not found)" if loaded else f"GPU {w}"
    return dict(sorted(options.items()))


def samples_hint(form: dict[str, Any], step_shape: dict | None = None) -> dict[str, Any] | None:
    """What Two copies means for the step size, as plain lines, or None for the other modes. With the data check's
    `step_shape` it states the real samples per step; the trainer's own warning (`two_copies_warning`) decides
    whether the step is too small for two cards. Raising tokens_per_step changes the training, so the suggestion
    says "for a new run" and never changes the field."""
    if form.get("gpu_mode") != "two_copies":
        return None
    try:
        tokens, longest = int(float(form.get("tokens_per_step"))), int(float(form.get("max_tokens")))
    except (TypeError, ValueError):
        return None
    lines: list[str] = []
    if step_shape:
        # the data check measured the real step plan: its warning and counts decide, not the longest-sample bound
        lines += step_shape_lines(step_shape, from_check=True)
        try:
            steps, ones = int(step_shape.get("steps") or 0), int(step_shape.get("one_sample_steps") or 0)
        except (TypeError, ValueError):
            steps = ones = 0
        warn = bool(step_shape.get("warning")) or (steps > 0 and ones * 2 > steps)
        if warn and step_shape.get("warning"):
            lines.append(str(step_shape["warning"]))
        elif warn:
            lines.append("Most steps hold a single sample, so the second card waits in those steps.")
    else:
        cfg = rcfg.RunConfig()
        cfg.gpus.mode, cfg.train.tokens_per_step, cfg.data.max_tokens = "two_copies", tokens, longest
        warn = rcfg.two_copies_warning(cfg) is not None
        if warn:
            lines.append(f"With {tokens:,} tokens a step and samples up to {longest:,} tokens, most steps hold one "
                         "sample, so the second card waits.")
    if warn:
        lines.append(f"For a new run, set Tokens per step to {2 * longest:,} or {4 * longest:,}: an even number of "
                     "samples a step keeps both cards busy. This makes steps bigger and fewer, so it changes the "
                     "training, and a resume refuses a changed value.")
    else:
        lines.append(f"Steps have room for at least two full-length samples ({tokens:,} tokens), so both cards can "
                     "work. A last step with a remainder can still hold one sample; an even number of samples a "
                     "step balances best.")
    return {"warn": warn, "lines": lines}


def layer_ranges(assignment: Any, devices: Any = None) -> str:
    """The split as text: a list with a card POSITION per layer (0 = the primary, as in gpus.devices) ->
    "GPU 0: layers 0-17; GPU 1: layers 18-39". `devices` (plan.json's gpus.devices) maps positions to GPU numbers,
    so devices [1, 0] reads "GPU 1: layers 0-17; GPU 0: ...". Text and other shapes are shown as they are."""
    def gpu(pos: int) -> int:
        if isinstance(devices, (list, tuple)) and 0 <= pos < len(devices) and isinstance(devices[pos], int):
            return devices[pos]
        return pos

    if isinstance(assignment, str):
        return assignment
    if isinstance(assignment, dict):
        return "; ".join(f"{k}: {v}" for k, v in assignment.items())
    if isinstance(assignment, (list, tuple)) and assignment and all(isinstance(x, int) for x in assignment):
        parts: list[str] = []
        start = 0
        for i in range(1, len(assignment) + 1):
            if i == len(assignment) or assignment[i] != assignment[start]:
                parts.append(f"GPU {gpu(assignment[start])}: layers {start}" + (f"-{i - 1}" if i - 1 > start else ""))
                start = i
        return "; ".join(parts)
    return ", ".join(str(a) for a in assignment) if isinstance(assignment, (list, tuple)) else str(assignment or "")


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
        "error": start_view.plain(fit.get("error")) if fit.get("ok") is False and fit.get("error") else None,
        "oom": oom_text,
        "fits": fit.get("fits"), "card": fit.get("card"),
        "allocated": memory_text(peak, limit), "reserved": memory_text(reserved, limit) if reserved is not None else None,
        "free": memory_text(fit.get("free_gb")) if fit.get("free_gb") is not None else None,
        "kept": fit.get("kept_blocks"), "seconds": sec, "tokens": tokens, "tokens_per_s": speed,
        "advice": [runconfig.plain_keys(a) for a in advice_lines(fit.get("advice"))],
        "mode": mode_name(fit.get("mode")) if fit.get("mode") not in (None, "one") else "",
        "cards": _fit_cards(fit),
    }


def _fit_cards(fit: dict) -> list[dict[str, Any]]:
    """One row per card of a two-card fit check (`cards` in fit.json): verdict, peak against the card's capacity, free
    memory, kept layers and, for Split, its layers. Empty for a 0.1.0 result or a one-card run."""
    cards = fit.get("cards")
    if not isinstance(cards, list) or len(cards) < 2:
        return []
    rows = []
    for pos, c in enumerate(cards):
        if not isinstance(c, dict):
            continue
        bits = []
        if c.get("peak_gb") is not None:
            bits.append("peak " + memory_text(c["peak_gb"], c.get("capacity_gb")))
        if c.get("peak_reserved_gb") is not None:
            bits.append("reserved " + memory_text(c["peak_reserved_gb"]))
        if c.get("free_gb") is not None:
            bits.append(memory_text(c["free_gb"]) + " free")
        if c.get("headroom_gb") is not None:
            bits.append(f"{fmt_gib(c['headroom_gb'])} GiB to spare")
        if c.get("kept_blocks") is not None:
            bits.append(f"{c['kept_blocks']} {'layer' if c['kept_blocks'] == 1 else 'layers'} kept")
        if c.get("layers"):
            bits.append(f"layers {c['layers']}")
        if c.get("seconds_per_step") is not None:
            bits.append(f"{float(c['seconds_per_step']):.1f} s a step")
        rows.append({"label": card_label(c, pos), "name": str(c.get("name") or ""), "fits": c.get("fits"),
                     "text": "; ".join(bits)})
    return rows


def _plan_card_rows(plan: dict) -> list[dict[str, Any]]:
    """One row per card of the planner's two-card estimate (`per_card` in plan.json): verdict, free memory, the
    estimate on the card, and its layers for Split."""
    rows = []
    for pos, c in enumerate(plan.get("per_card") or []):
        if not isinstance(c, dict):
            continue
        bits = []
        if c.get("free_gb") is not None:
            bits.append(memory_text(c["free_gb"]) + " free")
        if c.get("card_gb_estimate") is not None:
            bits.append(f"about {fmt_gib(c['card_gb_estimate'])} GiB needed on the card")
        if c.get("layers"):
            bits.append(f"layers {c['layers']}")
        rows.append({"label": card_label(c, pos), "name": str(c.get("name") or ""), "fits": c.get("fits"),
                     "text": "; ".join(bits)})
    return rows


def _format_fits(f: dict) -> Any:
    """Whether a base format fits in the plan's mode: `fits_mode` when the plan has it (Two copies and Split need
    every card to fit), else `fits_one_card` (a 0.1.0 plan)."""
    return f.get("fits_mode") if "fits_mode" in f else f.get("fits_one_card")


def _format_verdict(f: dict, plan: dict) -> str:
    where = f" in {mode_name(plan.get('mode'))}" if "fits_mode" in f and plan.get("mode") not in (None, "one") else ""
    return ("fits" if _format_fits(f) else "does not fit") + where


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
        source = str(plan.get("budget_source") or "")
        if source.startswith("memory.vram_limit_gb"):  # the key, maybe with "(card 0 has 3 GiB free)" after it
            rest = source.removeprefix("memory.vram_limit_gb").strip().removeprefix("(").removesuffix(")")
            source = "set by Memory limit" + (f"; {rest}" if rest else "")
        rows.append(("Memory budget", f"{fmt_gib(plan['budget_gb'], 2)} GiB" + (f" ({source})" if source else "")))
    for fmt, f in (plan.get("per_format") or {}).items():
        if isinstance(f, dict):
            rows.append((str(fmt), f"weights {fmt_gib(f.get('weights_gb'))} GiB, peak about "
                                   f"{fmt_gib(f.get('peak_gb_estimate'))} GiB allocated "
                                   f"({fmt_gib(f.get('card_gb_estimate'))} GiB on the card), "
                                   f"{fmt_gib(f.get('pinned_ram_gb'))} GiB pinned RAM: "
                                   + _format_verdict(f, plan)))
    for c in [] if plan.get("per_card") else plan.get("cards") or []:
        if isinstance(c, dict):
            fits = [k for k, v in (c.get("fits") or {}).items() if v]
            rows.append((f"Card {c.get('index', '?')}", f"{c.get('name', '')}, {fmt_gib(c.get('free_gb'))} of "
                                                        f"{fmt_gib(c.get('total_gb'))} GiB free; fits: "
                                                        f"{', '.join(fits) if fits else 'none'}"))
    if plan.get("mode") and plan.get("per_card"):
        rows.append(("Mode", mode_name(plan["mode"]) or str(plan["mode"])))
    if plan.get("assignment"):
        rows.append(("Layers on each card", layer_ranges(plan["assignment"], plan.get("devices"))))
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
                "suggestion": None, "advice": [], "cards": []}
    per = plan.get("per_format") if isinstance(plan.get("per_format"), dict) else None
    if per is not None:
        fmt = base_format or plan.get("base_format")
        fits = _format_fits(per[fmt]) if isinstance(per.get(fmt), dict) else None
        rows = _plan_rows(plan)
        per_card = [c.get("fits") for c in plan.get("per_card") or []
                    if isinstance(c, dict) and c.get("role") != "helper"]
        if per_card and None not in per_card:
            fits = all(per_card)  # two cards: every card has to fit (a too small helper card is only a warning)
    else:  # a plan of another shape: show what it holds
        fits = plan.get("fits")
        rows = flatten_pairs({k: v for k, v in plan.items() if k not in {"advice", "suggestion", "fits", "label"}})
    sug = plan.get("suggestion")
    suggestion: str | None = None  # one plain sentence: "Suggestion: int8 at 16,384 tokens (the config fits as it is)"
    if isinstance(sug, dict):
        reason = f" ({sug['reason']})" if sug.get("reason") else ""
        switch = mode_name(sug.get("mode")) if sug.get("mode") and sug.get("mode") != plan.get("mode") else ""
        if sug.get("base_format") and sug.get("max_tokens"):
            suggestion = (f"Suggestion: {switch}, " if switch else "Suggestion: ") + \
                f"{sug['base_format']} at {int(sug['max_tokens']):,} tokens{reason}"
        elif switch:
            suggestion = f"Suggestion: {switch}{reason}"
        elif reason:
            suggestion = f"Suggestion: {sug['reason']}"
    elif sug:
        suggestion = f"Suggestion: {sug}"
    return {"fits": fits, "rows": rows, "suggestion": suggestion, "caption": PLAN_CAPTION,
            "cards": _plan_card_rows(plan),
            "advice": [runconfig.plain_keys(a)
                       for a in advice_lines(plan.get("advice")) + advice_lines(plan.get("warnings"))]}


# ------------------------------------------------------------------------------------------------------------------
# The page
# ------------------------------------------------------------------------------------------------------------------

def probes_hint(form: dict[str, Any]) -> str:
    """What the probes file is, and what answers it before training: the base model, or a continued run's adapter."""
    run_from, step = str(form.get("start_run") or "").strip(), form.get("start_step")
    if run_from and step is None:
        step = start_view.checkpoints(run_from)[1]
    start = {"start": {"run": start_view.run_name(run_from), "step": step}} if run_from else None
    return (f"JSONL with {{id, prompt}} or {{id, messages}}. Answered by {keep.zero_name(start)} once, then at "
            "checkpoints.")


def _verdict_row(fits: Any, yes: str = "Fits", no: str = "Does not fit") -> None:
    if fits is None:
        return
    with ui.row().classes("rz-status items-center gap-1 no-wrap " + ("ok" if fits else "danger")):
        ui.icon("check_circle" if fits else "error").classes("text-base")
        ui.label(yes if fits else no)


def _card_rows(cards: list[dict[str, Any]], yes: str, no: str) -> None:
    """One line per card: a verdict word with its icon, the card, and the figures."""
    for c in cards:
        with ui.row().classes("items-center gap-2 no-wrap w-full"):
            fits = c.get("fits")
            if fits is not None:
                with ui.row().classes("rz-status items-center gap-1 no-wrap " + ("ok" if fits else "danger")):
                    ui.icon("check_circle" if fits else "error").classes("text-base")
                    ui.label(yes if fits else no)
            ui.label(f"{c['label']} {c['name']}".strip() + (f": {c['text']}" if c.get("text") else "")) \
                .classes("text-sm rz-num")


def render_fit(box: ui.element, summary: dict | None) -> None:
    box.clear()
    if summary is None:
        return
    with box:
        if summary.get("error"):
            ui.label(f"The fit check could not run: {summary['error']}").classes("text-sm rz-err")
        _verdict_row(summary["fits"])
        if summary.get("mode"):
            ui.label(f"Mode: {summary['mode']}").classes("text-sm")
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
        if summary.get("cards"):
            ui.label("Each card (the figures above are the fullest card's)").classes("rz-card-title")
            _card_rows(summary["cards"], "Fits", "Does not fit")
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
        if summary.get("cards"):
            _card_rows(summary["cards"], "Estimated to fit", "Estimated not to fit")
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
    root_error = ""
    if not str(form.get("name") or "").strip():
        form["name"] = "run-" + time.strftime("%Y%m%d")
        try:
            form["name"] = suggest_free_name(st.output_root(), form["name"], st.queue.reserved_names(st.output_root()))
        except OSError as e:  # a folder this user may not enter: the page says so instead of failing
            root_error = f"The output folder {st.output_root()} cannot be read ({e}). Choose another in Settings."
    registry: dict[str, ui.element] = {}
    with frame("train"):
        page_title("Train", "Set up the LoRA, check that it fits the card, then start.")
        if root_error:
            ui.label(root_error).classes("text-sm rz-warn")
        text, number, select, switch = bound_fields(form, lambda: preview(), registry)

        notes, st.loaded_notes = st.loaded_notes, []
        if notes:
            with card("Loaded settings", "history"):
                for kind, line in notes:
                    with ui.row().classes("items-start gap-2 no-wrap"):
                        if kind == "warn":
                            ui.icon("warning").classes("text-base rz-warn")
                        ui.label(line).classes("text-sm")

        def reload_with(*lines: str) -> None:
            """Build the page again from the changed form, and say what changed on it."""
            st.loaded_notes = [("info", line) for line in lines]
            st.save_form()
            ui.navigate.to("/train")

        with card("Presets", "bookmarks", "Model, longest sample, LoRA, training, memory, export and GPU settings. "
                                          "The rest of the Data page and the probes and pairs "
                                          "files are not part of a preset."):
            with ui.row().classes("w-full items-center gap-3"):
                preset_sel = ui.select(list(presets.list_presets()), label="Preset").props("outlined dense") \
                    .classes("w-72").mark("preset-select")
                apply_btn = button("Apply", icon="check").mark("preset-apply")
                save_as_btn = button("Save as", icon="save").mark("preset-save-as")
                delete_btn = button("Delete", icon="delete").mark("preset-delete")
                ui.space()
                reset_btn = button("Reset to defaults", icon="restart_alt").mark("reset-defaults")

        def apply_preset() -> None:
            name = preset_sel.value
            values = presets.list_presets().get(name) if name else None
            if values is None:
                notify_error("Choose a preset first.")
                return
            kept = presets.apply_preset(form, values)
            lines = [f"Applied the preset {name}."]
            if kept:
                parent = start_view.run_name(form.get("start_run"))
                lines.append(f"The LoRA settings and Base weights stay as {parent} has them, because this run "
                             "continues from it.")
            reload_with(*lines)

        async def save_as() -> None:
            with ui.dialog() as dialog, ui.card().classes("rulz-card w-[520px] max-w-[95vw] gap-3 p-5"):
                named(dialog, ui.label("Save as a preset").classes("text-lg font-semibold"))
                name_in = ui.input("Preset name", value=preset_sel.value or "").props("outlined dense autofocus") \
                    .classes("w-full").mark("preset-name")

                def submit() -> None:
                    dialog.submit(name_in.value or "")

                name_in.on("keydown.enter", submit)
                with ui.row().classes("w-full justify-end gap-2"):
                    button("Cancel", on_click=lambda: dialog.submit(None))
                    button("Save", on_click=submit, kind="primary") \
                        .mark("preset-save-ok")
            answer = await dialog
            if answer is None:
                return
            name = answer.strip()
            if name in presets.list_presets() and not await confirm(
                    "Replace this preset?", f"{name} is saved already.", ok_label="Replace"):
                return
            try:
                name = presets.save_preset(name, form)
            except (OSError, ValueError) as e:
                notify_error(f"Could not save the preset: {e}")
                return
            preset_sel.set_options(list(presets.list_presets()), value=name)
            notify_ok(f"Saved the preset {name}.")

        async def delete() -> None:
            name = preset_sel.value
            if not name:
                notify_error("Choose a preset first.")
                return
            if not await confirm("Delete this preset?", name, ok_label="Delete", primary=False):
                return
            try:
                presets.delete_preset(name)
            except OSError as e:
                notify_error(f"Could not delete the preset: {e}")
                return
            preset_sel.set_options(list(presets.list_presets()), value=None)
            notify_ok(f"Deleted the preset {name}.")

        async def reset_form() -> None:
            if not await confirm("Reset to defaults?",
                                 "Every field of the Data and Train pages goes back to its default, data sources "
                                 "included. Presets and runs are kept.", ok_label="Reset", primary=False):
                return
            root = st.output_root()
            form.clear()
            form.update(runconfig.form_defaults(str(root)))
            reload_with("Every field is back at its default.")

        apply_btn.on_click(apply_preset)
        save_as_btn.on_click(save_as)
        delete_btn.on_click(delete)
        reset_btn.on_click(reset_form)

        with card("Run", "label"):
            text("Run name", "name", "A folder of this name is made in the output folder. Letters, digits, dot, dash, "
                                     "underscore.", mono=True)
            where = ui.label("").classes("rz-hint rulz-mono")
            ui.label("The output folder is set on the Settings page.").classes("rz-hint")
            gpu_label = ui.label("").classes("text-sm")

        refresh_start = start_view.starting_card(st, form, registry, reload_with)
        # a continued run keeps the earlier run's LoRA: these are its values and cannot be changed (the card says why)
        continued = str(form.get("start_run") or "").strip()
        locked_note = f"Locked: this run continues from {start_view.run_name(continued)} (see Starting point)."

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
            if continued:
                registry["base_format"].disable()
                ui.label(locked_note.replace("Locked:", "Base weights are locked:")).classes("rz-hint")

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
            if continued:
                for key in runconfig.START_LOCKED:
                    registry[key].disable()
                ui.label(locked_note).classes("rz-hint").mark("lora-locked")

        with card("Training", "model_training"):
            with ui.row().classes("w-full gap-3 items-start"):
                for label, key, kw in (("Epochs", "epochs", {"minimum": 0}),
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
            with ui.row().classes("w-full gap-3 items-start"):
                with ui.column().classes("w-96 gap-0"):
                    switch("Keep the best checkpoint", "keep_best").mark("keep-best")
                    ui.label("The lowest held-out loss stays, besides the newest ones.") \
                        .classes("rz-hint")
                with ui.column().classes("w-[28rem]"):
                    number("Stop early after", "early_stop", minimum=0, integer=True,
                           hint="0 = off. Held-out measurements without improvement; 4 is a good start.") \
                        .mark("early-stop")
            early_note = ui.label("With Keep the best checkpoint off, the best one can already be deleted when the run "
                                  "stops early.").classes("text-sm rz-warn").mark("early-stop-note")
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

        with card("GPUs", "developer_board", "Which cards train, and how. Free memory is what each card has now."):
            mode_sel = select("Mode", "gpu_mode", runconfig.GPU_MODE_CHOICES)
            mode_note = ui.label("").classes("rz-hint")
            with ui.row().classes("w-full gap-3 items-start"):
                with ui.column().classes("w-96"):
                    primary_sel = select("Primary card", "gpu_primary",
                                         picker_options(st.gpus, [form.get("gpu_primary")], st.gpus_loaded),
                                         "The primary also holds the embedding, the head and the optimizer.")
                with ui.column().classes("w-96") as second_col:
                    second_sel = select("Second card", "gpu_second",
                                         picker_options(st.gpus, [form.get("gpu_second")], st.gpus_loaded))
            second_col.bind_visibility_from(form, "gpu_mode", backward=lambda v: v != "one")
            with ui.column().classes("w-96") as balance_col:
                select("Balance", "gpu_balance", runconfig.BALANCE_CHOICES,
                       "Auto gives the faster card more samples, measured as the run goes.")
            balance_col.bind_visibility_from(form, "gpu_mode", backward=lambda v: v == "two_copies")
            with ui.column().classes("w-full") as plan_col:
                with ui.expansion("Advanced: set the layers of each card by hand", icon="tune").classes("w-full"):
                    text("Split plan", "gpu_split_plan", "Empty: split by each card's free memory. Format: "
                                                          "cuda:0=0-17;cuda:1=18-39", mono=True)
            plan_col.bind_visibility_from(form, "gpu_mode", backward=lambda v: v == "split")
            helper_cards_note = ui.label(
                "Primary card is the training card; Second card is the helper card."
            ).classes("rz-hint")
            helper_cards_note.bind_visibility_from(form, "gpu_mode", backward=lambda v: v == "train_helper")
            helper_idle_note = ui.label(
                "Nothing to evaluate yet: set a probes file or preference pairs files in the Evaluation card below, or "
                "the second card idles and no helper starts."
            ).classes("text-sm rz-warn").mark("helper-idle-note")
            helper_idle_note.set_visibility(False)
            mode_text = ui.label("").classes("text-sm")
            hint_box = ui.column().classes("w-full gap-1")

        with card("Evaluation", "fact_check", "Probes and preference pairs measured during training; never changes "
                                               "what a step computes."):
            probes_el = file_input("Probes file (optional)", str(form.get("eval_probes") or ""),
                                   title="Choose a probes JSONL file", hint=probes_hint(form))
            probes_el.on_value_change(lambda e: (form.__setitem__("eval_probes", e.value), fill_hint()))
            registry["eval_probes"] = probes_el
            with ui.expansion("Write probes here", icon="edit_note").classes("w-full"):
                probes_editor = ui.textarea(
                    "Prompts (one per line, or JSONL rows)",
                    placeholder="Explain what a stack frame is.\nSummarize the difference between a process and a thread.",
                ).props("outlined dense rows=4 stack-label input-class=rulz-mono").classes("w-full").mark("inline-probes-editor")
                with ui.row().classes("items-center gap-3"):
                    save_probes_btn = button("Save probes file", icon="save").mark("save-probes-btn")
                    probes_save_note = ui.label("").classes("rz-hint rulz-mono")

                def save_inline_probes() -> None:
                    try:
                        rows = parse_inline_probes(probes_editor.value or "")
                        body = probes_body(rows)
                    except ValueError as e:
                        notify_error(e)
                        return
                    if not rows:
                        notify_error("Enter at least one prompt first.")
                        return
                    try:
                        dest = probes_save_path(st.output_root(), str(form.get("name") or "run"), body)
                        write_probes_file(dest, rows)
                    except OSError as e:
                        notify_error(f"Could not save probes: {e}")
                        return
                    form["eval_probes"] = str(dest)
                    probes_el.set_value(str(dest))
                    probes_save_note.set_text(f"Saved {len(rows)} probes to {dest}")
                    notify_ok(f"Saved {len(rows)} probes.")

                save_probes_btn.on_click(save_inline_probes)

            with ui.row().classes("w-full gap-3 items-start"):
                with ui.column().classes("w-56"):
                    number("Probe every (checkpoints)", "eval_probe_every", minimum=1, integer=True,
                           hint="Answer probes at every Nth checkpoint.")
                with ui.column().classes("w-56"):
                    number("Max answer tokens", "eval_max_new_tokens", minimum=1, maximum=8192, integer=True,
                           hint="Default answer length per probe.")

            ui.label("Preference pairs files (optional)").classes("text-sm font-medium")
            ui.label("LLM Suite Writing pairs.jsonl files ({prompt, chosen, rejected, meta}).").classes("rz-hint")
            if not isinstance(form.get("eval_pairs"), list):
                form["eval_pairs"] = runconfig._path_list(form.get("eval_pairs"))  # noqa: SLF001
            pairs_box = ui.column().classes("w-full gap-2")

            def render_pairs() -> None:
                pairs_box.clear()
                pairs = form.get("eval_pairs") or []
                with pairs_box:
                    for idx, val in enumerate(pairs):
                        with ui.row().classes("w-full items-center gap-2 no-wrap"):
                            with ui.column().classes("flex-1 min-w-0"):
                                p_el = file_input(f"Pairs file {idx + 1}", str(val),
                                                  title="Choose a pairs.jsonl file")
                                p_el.on_value_change(lambda e, i=idx: _set_pair(i, e.value))
                            button("Remove", icon="close", on_click=lambda _=None, i=idx: _remove_pair(i))

            def _set_pair(idx: int, value: Any) -> None:
                pairs = list(form.get("eval_pairs") or [])
                if 0 <= idx < len(pairs):
                    pairs[idx] = str(value or "")
                    form["eval_pairs"] = pairs
                    fill_hint()

            def _add_pair() -> None:
                pairs = list(form.get("eval_pairs") or [])
                pairs.append("")
                form["eval_pairs"] = pairs
                render_pairs()
                fill_hint()

            def _remove_pair(idx: int) -> None:
                pairs = list(form.get("eval_pairs") or [])
                if 0 <= idx < len(pairs):
                    pairs.pop(idx)
                    form["eval_pairs"] = pairs
                    render_pairs()
                    fill_hint()

            render_pairs()
            with ui.row().classes("w-full items-center gap-3"):
                button("Add pairs file", icon="add", on_click=_add_pair).mark("add-pairs-btn")
            with ui.column().classes("w-64"):
                number("Preference pairs every (steps)", "eval_pairs_every", minimum=0, integer=True,
                       hint="0 measures preference accuracy at the held-out loss steps.")
            helper_pairs_note = ui.label(
                "In Train + helper mode, preference pairs run on the helper card at checkpoints only "
                "(Preference pairs every is ignored)."
            ).classes("rz-hint")
            helper_pairs_note.bind_visibility_from(form, "gpu_mode", backward=lambda v: v == "train_helper")

        with card("Export", "inventory_2", "Runs at the end of training. The PEFT folder is always written."):
            switch("Also write the GGUF adapter (for LLM Suite and llama.cpp)", "export_gguf")
            switch("Check the GGUF adapter against llama.cpp (needs about 5 GB of free RAM for an 8B model)",
                   "logits_check")
            switch("Also export the best checkpoint", "export_best").mark("export-best")
            ui.label("The one with the lowest held-out loss, when it is not the last one. It is kept for that and "
                     "written into exports/ with the same settings.").classes("rz-hint")

        with card("Does it fit?", "straighten", "An estimate first (instant, nothing loaded), then a real check on the "
                                                 "GPU (loads the model, runs one step on the longest sample, saves "
                                                 "nothing)."):
            with ui.row().classes("items-center gap-3"):
                plan_btn = button("Estimate fit", icon="calculate")
                fit_btn = button("Check fit on the GPU", icon="speed")
                fit_stop_btn = button("Force stop", icon="stop_circle").mark("fit-force-stop")
                fit_stop_btn.set_visibility(False)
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
            with ui.row().classes("items-center gap-3"):
                start_btn = button("Start training", icon="play_arrow", kind="primary", large=True)
                add_btn = button("Add to queue", icon="playlist_add", large=True).mark("add-to-queue")
                add_btn.set_visibility(st.runner is not None)  # without a runner nothing would start a queued run
            ui.label("Writes config.yaml into the run folder and starts the trainer. Only one training, fit check or "
                     "export runs at a time.").classes("rz-hint")
            if st.runner is not None:
                ui.label("Add to queue starts the run by itself once the cards are free, with the settings and data "
                         "files as they are now.").classes("rz-hint")
            with ui.row().classes("w-full items-center gap-3") as queue_row:
                queue_label = ui.label("").classes("text-sm rz-num").mark("queue-line")
                ui.link("Open the Monitor", "/monitor").classes("rz-link text-sm")
            queue_row.set_visibility(False)

        # ---------------------------------------------------------------------------------------------------------
        def preview() -> None:
            name = safe_job_name(str(form.get("name") or ""))
            where.set_text(f"Run folder: {st.output_root() / name}")
            early_note.set_visibility(bool(form.get("early_stop"))
                                      and not (form.get("keep_best") or form.get("export_best")))
            fill_hint()
            start_changed()

        def start_changed() -> None:
            refresh_start()
            hint = probes_hint(form)
            if shown.get("probes_hint") != hint:
                shown["probes_hint"] = hint
                set_hint(probes_el, hint)

        def fill_hint() -> None:
            """The mode's one-line description and, for Two copies, the samples-per-step lines."""
            mode_text.set_text(runconfig.GPU_MODE_NOTES.get(str(form.get("gpu_mode")), ""))
            helper_idle_note.set_visibility(form.get("gpu_mode") == "train_helper"
                                            and not str(form.get("eval_probes") or "").strip()
                                            and not runconfig._path_list(form.get("eval_pairs")))  # noqa: SLF001
            hint = samples_hint(form, step_shape_of(st.prep.result()) if st.prep.current_job_dir() else None)
            key = repr(hint)
            if shown.get("hint") == key:
                return
            shown["hint"] = key
            hint_box.clear()
            if hint:
                with hint_box:
                    for i, line in enumerate(hint["lines"]):
                        with ui.row().classes("items-start gap-2 no-wrap"):
                            if i == 0:
                                ui.icon("warning" if hint["warn"] else "check_circle").classes(
                                    "text-base " + ("rz-warn" if hint["warn"] else "rz-ok"))
                            ui.label(line).classes("text-sm" + ("" if i == 0 else " rulz-muted"))

        def fill_gpus() -> None:
            """Show the cards found: the pickers list each card with its free memory, and Two copies and Split model
            stay greyed out (with the reason) while fewer than two cards are visible."""
            cards = st.gpus
            if len(cards) >= 2:
                first = [c["index"] for c in cards if isinstance(c.get("index"), int)]
                if form.get("gpu_primary") not in first and first:
                    form["gpu_primary"] = first[0]
                if form.get("gpu_second") is None or form.get("gpu_second") == form.get("gpu_primary"):
                    form["gpu_second"] = next((i for i in first if i != form.get("gpu_primary")), None)
            elif len(cards) == 1 and isinstance(cards[0].get("index"), int):
                form["gpu_primary"] = cards[0]["index"]
            primary_sel.set_options(picker_options(cards, [form.get("gpu_primary")], st.gpus_loaded), value=form.get("gpu_primary"))
            second_sel.set_options(picker_options(cards, [form.get("gpu_second")], st.gpus_loaded), value=form.get("gpu_second"))
            labels, disabled, reason = mode_choices_state(len(cards), st.gpus_loaded)
            mode_sel.set_options(labels)  # rebuilds the Quasar options, so "disable" goes on afterwards
            with mode_sel._props.suspend_updates():  # noqa: SLF001  (each change would rebuild the options)
                for opt, key in zip(mode_sel._props["options"], labels):  # noqa: SLF001
                    opt["disable"] = key in disabled
            ui.element.update(mode_sel)  # not Select.update(), which would rebuild the options again
            if form.get("gpu_mode") in disabled:
                reason += " The saved choice cannot run here; pick One card."
            mode_note.set_text(reason)

        def problem_note(problem: runconfig.ConfigProblem) -> runconfig.ConfigProblem:
            if problem.field in DATA_FIELDS:
                return runconfig.ConfigProblem(problem.message + " (set on the Data page)", problem.field)
            return problem

        def run_config(work, *, for_training: bool = False):
            """(yaml text, problem) for a check in `work`, or for the run itself."""
            form["output_root"] = str(st.output_root())
            return runconfig.check_config_text(form, work, llama_cpp_dir=st.settings.effective_llama_cpp_dir())

        def prepared() -> tuple[Path, dict] | None:
            """(run folder, config) of the form as it is now, for Start and Add to queue; None when it cannot run, with
            the reason shown."""
            st.save_form()
            name = str(form.get("name") or "").strip()
            err = job_name_error(name)
            if err:
                show_problem(runconfig.ConfigProblem(err, "name"), registry)
                return None
            root = st.output_root()
            job_dir = root / name
            reserved = st.queue.reserved_names(root)  # a queued run's folder does not exist yet
            try:
                used = job_taken(root, name)
                free = suggest_free_name(root, name, reserved) if used or name.casefold() in reserved else ""
            except OSError as e:
                notify_error(f"The output folder {root} cannot be read ({e}). Choose another in Settings.")
                return None
            if free:
                form["name"] = free
                registry["name"].set_value(free)  # the field and the folder line show what the next click starts
                why = f"The run folder {job_dir} already holds a run." if used else \
                    f"A run named {name} is in the queue already."
                show_problem(runconfig.ConfigProblem(f"{why} Use another name, for example {free}.", "name"), registry)
                return None
            problem = two_card_problem(form.get("gpu_mode"), len(st.gpus), st.gpus_loaded)
            if problem is not None:
                show_problem(problem, registry)
                return None
            res = runconfig.build(form, job_dir, llama_cpp_dir=st.settings.effective_llama_cpp_dir())
            problem = res.problem or runconfig.eval_file_problem(form, st.jobs.cwd)
            if problem is None and (why := starting.problem(res.cfg, job_dir)):
                problem = runconfig.ConfigProblem(start_view.plain(why), runconfig.problem_field(why) or "start_step")
            if problem is not None:
                show_problem(problem_note(problem), registry)
                return None
            show_problem(None, registry)
            return job_dir, res.raw

        async def add_to_queue(job_dir: Path, raw: dict) -> None:
            if shown.get("adding"):
                return
            shown["adding"] = True
            add_btn.set_enabled(False)
            add_btn.set_text("Reading the data files...")  # they are hashed now, which can take minutes
            name, root = job_dir.name, job_dir.parent
            try:
                entry = await run.io_bound(st.queue.add, raw, name, root, st.jobs.cwd)
            except Exception as e:  # noqa: BLE001
                if not add_btn.is_deleted:
                    notify_error(e)
                return
            finally:
                shown["adding"] = False
                if not add_btn.is_deleted:
                    add_btn.set_enabled(True)
                    add_btn.set_text("Add to queue")
            message = f"Added {name} to the queue."
            if pinned := entry.get("pinned"):
                message += (f" Step {pinned['step']} of {pinned['run']} is now pinned, because {name} starts from it. "
                            "Unpin it on the Monitor page when you no longer need it.")
            if str(form.get("name") or "").strip() == name:  # (else another name was typed meanwhile)
                form["name"] = suggest_free_name(root, name, st.queue.reserved_names(root))
                st.save_form()
                message += f" The next run is named {form['name']}."
            if add_btn.is_deleted:  # the page was left while the files were read
                return
            registry["name"].set_value(form["name"])
            if st.queue.peek()["paused"] is not None:
                message += " The queue is paused: press Continue on the Monitor page."
            notify_ok(message)
            refresh()

        async def queue_clicked() -> None:
            if (ready := prepared()) is not None:
                await add_to_queue(*ready)

        async def start_training() -> None:
            if (ready := prepared()) is None:
                return
            job_dir, raw = ready  # built before the question, so later edits do not slip in
            if st.taskscores.is_running():
                queue = st.runner is not None
                options = ([("queue", "Add to queue")] if queue else []) + [("start", "Start anyway")]
                choice = await choose("Task scores is running", TASKSCORES_BUSY
                                      + (" You can add it to the queue instead." if queue else ""), options)
                if choice == "queue":
                    await add_to_queue(job_dir, raw)
                if choice != "start":
                    return
            try:
                st.jobs.start(job_dir, runconfig.to_yaml(raw))
            except Exception as e:  # noqa: BLE001
                notify_error(e)
                return
            st.monitor_job = str(job_dir)
            notify_ok("Training started.")
            ui.navigate.to("/monitor")

        start_btn.on_click(start_training)
        add_btn.on_click(queue_clicked)
        shown: dict[str, Any] = {}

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

        async def force_stop_fit() -> None:
            if not st.fit.is_running():
                refresh()
                return
            if not await confirm("Stop the fit check now?", "Its result is not kept.", ok_label="Stop now",
                                 primary=False):
                return
            try:
                stopped = await run.io_bound(st.fit.force_stop)
            except Exception as e:  # noqa: BLE001
                notify_error(e)
                return
            if stopped:
                notify_ok("Fit check stopped")
            else:
                ui.notify("The fit check had already ended.")
            refresh()

        plan_btn.on_click(start_plan)
        fit_btn.on_click(start_fit)
        fit_stop_btn.on_click(force_stop_fit)

        def refresh() -> None:
            plan_running, fit_running = st.plan.is_running(), st.fit.is_running()
            plan_btn.set_enabled(not plan_running)
            fit_btn.set_enabled(not fit_running and not st.jobs.is_running() and not st.export.is_running())
            start_btn.set_enabled(not st.jobs.is_running() and not fit_running and not st.export.is_running())
            line = queue_view.queue_line(st.queue.peek(), st.runner.view) if st.runner is not None else ""
            queue_label.set_text(line)
            queue_row.set_visibility(bool(line))
            messages = []
            if plan_running:
                messages.append("Estimating...")
            if fit_running:
                messages.append("Loading the model and running one step on the GPU...")
            fit_status.set_text(" ".join(messages))
            fit_log_box.set_visibility(fit_running)
            fit_stop_btn.set_visibility(fit_running)
            if fit_running:
                fit_log.set_text(st.fit.tail(FIT_LOG_LINES))
            for key, job, render, summarize in (("plan", st.plan, render_plan, lambda r: plan_summary(r, form.get("base_format"))),
                                                ("fit", st.fit, render_fit, fit_summary)):
                work = job.current_job_dir()
                if work is None or job.is_running():
                    continue
                result = job.result()
                forced = bool((job.last_exit() or {}).get("forced")) if result is None else False
                sig = (str(work), repr(result)[:200], form.get("base_format") if key == "plan" else None, forced)
                if shown.get(key) == sig:
                    continue
                shown[key] = sig
                box = plan_box if key == "plan" else fit_box
                if result is None and forced:
                    box.clear()
                    with box:
                        ui.label(f"The {job.kind} was stopped.").classes("text-sm")
                elif result is None:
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
            await run.io_bound(st.get_gpus, True)
            fill_gpus()
            fill_hint()

        preview()
        refresh()
        fill_gpus()
        ui.timer(1.0, refresh)
        ui.timer(2.0, start_changed)  # the earlier run's checkpoints, or a refused start
        ui.timer(2.0, st.save_form)
        ui.timer(0.1, load_gpu, once=True)
