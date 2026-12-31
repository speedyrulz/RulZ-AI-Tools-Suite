"""Monitor page: one run, live. Reads `<run>/status.json` (written by rulzllm.train) and `train.log`.

State badge (word and icon), progress, train-loss and held-out charts, tokens per second, memory as numbers against the
limit, time left, the log tail, **Stop** (writes STOP: the trainer finishes the step, saves, exports and ends),
**Resume** for a stopped, failed or interrupted run (`--resume`), checkpoints (marked Best and Pinned, with Pin /
Unpin) and exports, and the earlier runs. A run
started outside this WebUI (the command line) shows as running, by its folder's lock (rulzllm/runlock.py).

The helpers at the top are pure (no NiceGUI elements), so the tests call them with a status dict.
"""
from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Any

from nicegui import run, ui

from .. import keep
from ..runlock import is_held
from . import presets, queue_view, start_view, state
from .compare_page import probe_steps
from .export_page import (EFFECT_TOO_SMALL, best_export_error, best_note, check_lines, checkpoint_marks,
                          checkpoint_rows, export_tags, export_title, pin_and_say, pins_state)
from .frame import STATUS, StatusBadge, choose, confirm, frame, notify_error, notify_ok, open_folder
from .jobs import (ACTIVE_STATES, CONSOLE_FILE, LOG_FILE, JobError, display_state, has_resume_point, list_checkpoints,
                   list_exports,
                   list_runs, read_json, read_status, request_stop, run_folder_target, safe_relative, tail_lines)
from .theme import button, focus_later
from .train_page import TASKSCORES_BUSY, card_label, memory_text, mode_name
from .train_queue import waiting_count
from .widgets import card, page_title

LOG_LINES = 200
RESUMABLE = ("stopped", "failed", "interrupted")
STOP_ASKS = [("pause", "Stop and pause the queue"), ("next", "Stop, then start the next run")]
ROLE_TEXT = {"primary": "Primary", "replica": "Copy", "split": "Split part", "helper": "Helper"}
HELPER_STATUS = {  # the states rulzllm.helper writes to helper.json
    "starting": ("Starting", "hourglass_top", "info"),
    "loading": ("Loading the model", "memory", "info"),
    "idle": ("Waiting for the next checkpoint", "schedule", "info"),
    "evaluating": ("Evaluating", "analytics", "ok"),
    "stopped": ("Stopped", "stop_circle", "info"),
    "crashed": ("Crashed", "error", "danger"),
}
BEFORE_TRAINING = ("starting", "preparing", "downloading", "loading", "calibrating")
HELPER_RESULT = {"timeout": "The trainer stopped it after waiting for the last checkpoint.",
                 "crashed": "It ended with an error (see helper.log in the run folder).",
                 "not started": "It could not be started."}
CARD_COLUMNS = ("Card", "Role", "Layers", "Tokens per second", "Last step", "Step time", "Waited", "Peak memory",
                "Kept layers")


# ------------------------------------------------------------------------------------------------------------------
# Pure helpers
# ------------------------------------------------------------------------------------------------------------------

def fmt_when(ts) -> str:
    try:
        return datetime.fromtimestamp(float(ts)).strftime("%Y-%m-%d %H:%M")
    except (TypeError, ValueError, OSError):
        return ""


def fmt_eta(seconds: Any) -> str:
    """"1 h 05 min", "12 min", "40 s"; "-" when unknown."""
    try:
        s = int(float(seconds))
    except (TypeError, ValueError):
        return "-"
    if s < 0:
        return "-"
    if s >= 3600:
        return f"{s // 3600} h {s % 3600 // 60:02d} min"
    if s >= 60:
        return f"{s // 60} min"
    return f"{s} s"


def fmt_num(v: Any, digits: int = 4) -> str:
    try:
        return f"{float(v):.{digits}f}"
    except (TypeError, ValueError):
        return "-"


def fmt_lr(v: Any) -> str:
    try:
        return f"{float(v):.2e}"
    except (TypeError, ValueError):
        return "-"


def progress_fraction(status: dict | None) -> float:
    try:
        step, steps = float(status.get("step") or 0), float(status.get("steps") or 0)
    except (AttributeError, TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, step / steps)) if steps > 0 else 0.0


def progress_text(status: dict | None) -> str:
    """"Step 12 of 60, epoch 0.40" (plus what the trainer is doing while it is not training)."""
    if not status:
        return "Waiting for the trainer to write its first status..."
    text = f"Step {int(status.get('step') or 0)} of {int(status.get('steps') or 0)}"
    if status.get("epoch") is not None:
        text += f", epoch {fmt_num(status['epoch'], 2)}"
    if status.get("resumed_from"):
        text += f" (resumed from step {int(status['resumed_from'])})"
    return text


def memory_limit(status: dict | None) -> float | None:
    """The limit the run's memory is shown against: `memory.vram_limit_gb` as the trainer applied it, else as the
    calibration recorded it, else the card's size."""
    if not status:
        return None
    lim = status.get("vram_limit")
    if isinstance(lim, dict):
        for key in ("limit_gb", "card_gb"):
            if isinstance(lim.get(key), (int, float)):
                return float(lim[key])
    cal = status.get("calibration")
    if isinstance(cal, dict) and isinstance(cal.get("vram_limit_gb"), (int, float)):
        return float(cal["vram_limit_gb"])
    return None


def cards_of(status: dict | None) -> list[dict]:
    """The per-card rows of status.json (`cards`); empty for a 0.1.0 status, which has none."""
    cards = (status or {}).get("cards")
    return [c for c in cards if isinstance(c, dict)] if isinstance(cards, list) else []


def _seconds(v: Any) -> str:
    try:
        return f"{float(v):.1f} s"
    except (TypeError, ValueError):
        return "-"


def card_table(status: dict | None) -> list[dict[str, str]]:
    """One row of text per card for the Monitor's table: the card and its role, its layers (Split), speed, what the
    last step gave it (tokens and samples), how long that took, how long it waited for the other card, its peak
    memory against its own limit, and its kept layers. A missing field shows "-"."""
    rows = []
    for pos, c in enumerate(cards_of(status)):
        tps = c.get("tokens_per_s")
        tokens, samples = c.get("step_tokens"), c.get("step_samples")
        last = "-"
        if isinstance(tokens, (int, float)):
            last = f"{int(tokens):,} tokens"
            if isinstance(samples, (int, float)):
                last += f", {int(samples)} sample" + ("" if int(samples) == 1 else "s")
        name = str(c.get("name") or "")
        rows.append({
            "Card": card_label(c, pos) + (f" {name}" if name else ""),
            "Role": ROLE_TEXT.get(str(c.get("role")), str(c.get("role") or "-")),
            "Layers": str(c.get("layers") or "all"),
            "Tokens per second": f"{float(tps):.0f}" if isinstance(tps, (int, float)) else "-",
            "Last step": last,
            "Step time": _seconds(c.get("step_seconds")),
            "Waited": _seconds(c.get("waited_seconds")),
            "Peak memory": memory_text(c.get("vram_peak_gb"), c.get("vram_limit_gb")),
            "Kept layers": "-" if c.get("kept_blocks") is None else str(c["kept_blocks"]),
        })
    return rows


def balance_lines(status: dict | None) -> list[str]:
    """The Two copies balance in words: which card takes how much of the step's tokens and which card waits for the
    other ("GPU 0 takes 58% of the tokens; GPU 1 waits 2.1 s a step"), then the measured speeds the split is based
    on. The share comes from the last step's tokens, else from `balance.shares`. Empty for the other modes."""
    st = status or {}
    cards = cards_of(st)
    if (st.get("gpus") or {}).get("mode") != "two_copies" or len(cards) < 2:
        return []
    cards = cards[:2]
    tokens = [c.get("step_tokens") for c in cards]
    shares: list[float] | None = None
    if all(isinstance(t, (int, float)) for t in tokens) and sum(tokens) > 0:
        shares = [t / sum(tokens) for t in tokens]
    else:
        raw = (st.get("balance") or {}).get("shares")
        if isinstance(raw, list) and len(raw) >= 2 and all(isinstance(x, (int, float)) for x in raw[:2]) \
                and sum(raw[:2]) > 0:
            shares = [x / sum(raw[:2]) for x in raw[:2]]
    parts = []
    if shares is not None:
        top = 0 if shares[0] >= shares[1] else 1
        parts.append(f"{card_label(cards[top], top)} takes {shares[top] * 100:.0f}% of the tokens")
    waits = [(float(c["waited_seconds"]), i) for i, c in enumerate(cards)
             if isinstance(c.get("waited_seconds"), (int, float))]
    if waits:
        longest, who = max(waits, key=lambda w: w[0])
        parts.append(f"{card_label(cards[who], who)} waits {longest:.1f} s a step" if longest >= 0.05 else "neither card waits")
    lines = ["; ".join(parts)] if parts else []
    bal = st.get("balance") if isinstance(st.get("balance"), dict) else {}
    speeds = bal.get("speeds")
    if (st.get("gpus") or {}).get("balance") == "even":
        lines.append("Balance is even: both cards are given equal shares.")
    elif isinstance(speeds, list) and len(speeds) >= 2 and all(isinstance(x, (int, float)) for x in speeds[:2]):
        text = ", ".join(f"{card_label(c, i)} {float(x):,.0f} tokens/s" for i, (c, x) in enumerate(zip(cards, speeds)))
        when = f" (decided at step {int(bal['decided_at'])})" if isinstance(bal.get("decided_at"), (int, float)) else ""
        lines.append(f"Shares follow the measured speeds: {text}{when}.")
    return lines


def gpus_title(status: dict | None) -> str:
    """"Two copies on 2 cards" for the table's hint, "" when the status has no mode."""
    mode = ((status or {}).get("gpus") or {}).get("mode")
    return mode_name(mode)


def memory_lines(status: dict | None) -> list[tuple[str, str]]:
    """Memory as numbers against the limit ("12.6 of 14.8 GiB"), never raw JSON. Empty on a run that never used CUDA."""
    if not status:
        return []
    limit = memory_limit(status)
    rows: list[tuple[str, str]] = []
    several = len(cards_of(status)) > 1  # vram_* is the fullest card's: the per-card figures are in the table
    for label, key in (("Peak allocated", "vram_peak_gb"), ("Peak reserved", "vram_peak_reserved_gb"),
                       ("Last step, allocated", "vram_step_gb"), ("Predicted peak (reserved)", "vram_predicted_peak_gb")):
        if status.get(key) is not None:
            rows.append((label + (" (fullest card)" if several else ""), memory_text(status[key], limit)))
    if status.get("kept_blocks") is not None:
        source = status.get("kept_source")
        rows.append(("Layers that keep activations", f"{int(status['kept_blocks'])}" + (f" ({source})" if source else "")))
    return rows


def last_held_out(status: dict | None) -> tuple[int, float] | None:
    rows = (status or {}).get("held_out") or []
    for row in reversed(rows):
        try:
            return int(row[0]), float(row[1])
        except (TypeError, ValueError, IndexError):
            continue
    return None


def _axis(palette: dict[str, str]) -> dict:
    return {"axisLine": {"lineStyle": {"color": palette["border"]}}, "axisLabel": {"color": palette["faint"]},
            "splitLine": {"lineStyle": {"color": palette["border"]}}, "nameTextStyle": {"color": palette["muted"]}}


def chart_options(points: list, palette: dict[str, str], *, symbols: bool = False) -> dict:
    """A loss chart: a thin accent line over the step, grid lines in the border colour. `points` is [[step, loss]]."""
    return {
        "animation": False, "backgroundColor": "transparent", "textStyle": {"color": palette["muted"]},
        "grid": {"left": 52, "right": 16, "top": 16, "bottom": 28},
        "tooltip": {"trigger": "axis", "backgroundColor": palette["surface"], "borderColor": palette["border"],
                    "textStyle": {"color": palette["text"]}},
        "xAxis": {"type": "value", "name": "step", "nameLocation": "middle", "nameGap": 22, "min": 0, **_axis(palette)},
        "yAxis": {"type": "value", "scale": True, **_axis(palette)},
        "series": [{"type": "line", "showSymbol": symbols, "data": points,
                    "lineStyle": {"width": 1.5, "color": palette["accent"]}, "itemStyle": {"color": palette["accent"]}}],
    }


def read_helper(job_dir: str | Path, status: dict | None = None) -> dict | None:
    """The evaluation helper's account: `<job>/helper.json` (the helper's own file, always the freshest) laid over the
    `helper` block of status.json (the same, plus `process` {pid, running, exit_code} and `result`, which only the
    trainer knows). None for a run without a helper."""
    mirrored = (status or {}).get("helper")
    mirrored = mirrored if isinstance(mirrored, dict) else None
    own = read_json(Path(job_dir) / "helper.json")
    if mirrored is None:
        return own
    return {**mirrored, **own} if own else mirrored


def _format_step_list(steps: list[int], start: dict | None = None) -> str:
    """`start`: status.json `start` of a continued run, whose step 0 is the earlier run's adapter."""
    return ", ".join(start_view.zero_label(start) if s == 0 else f"step {s}" for s in steps)


def _num(v: Any) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def preference_data(status: dict | None) -> tuple[list[list[float]], float | None, dict[str, Any] | None]:
    """Parse `status.preference` (`[[step, accuracy, margin, n], ...]`) into ECharts points `[[step, pct]]`,
    the base model's accuracy percentage at step 0 (or None), and the latest measurement dict (or None). A row with
    no accuracy (null) is left out."""
    raw = (status or {}).get("preference")
    if not isinstance(raw, list) or not raw:
        return [], None, None
    parsed: list[dict[str, Any]] = []
    for row in raw:
        try:
            if isinstance(row, dict):
                step = int(row["step"])
                acc = float(row["accuracy"])
                margin = float(row["margin"]) if row.get("margin") is not None else None
                n = int(row["n"]) if row.get("n") is not None else None
            elif isinstance(row, (list, tuple)) and len(row) >= 2:
                step = int(row[0])
                acc = float(row[1])
                margin = float(row[2]) if len(row) > 2 and row[2] is not None else None
                n = int(row[3]) if len(row) > 3 and row[3] is not None else None
            else:
                continue
        except (KeyError, TypeError, ValueError):
            continue
        pct = acc * 100.0 if acc <= 1.0 else acc
        parsed.append({"step": step, "accuracy_pct": round(pct, 2), "margin": margin, "n": n})
    if not parsed:
        return [], None, None
    parsed.sort(key=lambda r: r["step"])
    base_pct = next((r["accuracy_pct"] for r in parsed if r["step"] == 0), None)
    points = [[r["step"], r["accuracy_pct"]] for r in parsed]
    return points, base_pct, parsed[-1]


def preference_extra(status: dict | None) -> list[str]:
    """The quieter lines under the preference chart: the latest per-token accuracy and margin (`preference_per_token`
    rows [step, accuracy, margin]) and what the pairs were (`preference_info`: read, scored, refused, evaluation only).
    Nothing for a run without pairs; null numbers are left out."""
    st = status or {}
    lines: list[str] = []
    rows = [r for r in (st.get("preference_per_token") or []) if isinstance(r, (list, tuple)) and len(r) >= 2]
    if rows:
        step, acc = rows[-1][0], _num(rows[-1][1])
        margin = _num(rows[-1][2]) if len(rows[-1]) > 2 else None
        if acc is not None:
            bits = [f"per token {acc * 100:.1f}% (step {step})"]
            if margin is not None:
                bits.append(f"margin {margin:.4f}")
            lines.append("Preference accuracy, " + ", ".join(bits))
    info = st.get("preference_info")
    if isinstance(info, dict):
        scored, read = info.get("scored"), info.get("read")
        text = f"{scored} pairs scored" if isinstance(scored, int) else "Pairs"
        if isinstance(read, int):
            text += f" of {read} read"
        parts = []
        if isinstance(info.get("held_out"), int) and info["held_out"]:
            parts.append(f"{info['held_out']} held out by the run's own split")
        if isinstance(info.get("unmatched"), int) and info["unmatched"]:
            parts.append(f"{info['unmatched']} not in its training data")
        if parts:
            text += ": " + ", ".join(parts)
        text += " (every pair: evaluation only)" if info.get("evaluation_only") else ""
        refused = info.get("refused")
        if isinstance(refused, dict) and refused:
            text += "; refused: " + ", ".join(f"{n} {why}" for why, n in refused.items())
        left_out = info.get("trained_left_out")
        if isinstance(left_out, int) and left_out:
            text += f"; {left_out} trained-on pairs left out"
            if st.get("start"):
                text += " (trained by this run or an earlier one)"
        lines.append(text)
    if (st.get("gpus") or {}).get("mode") == "train_helper" and (rows or isinstance(info, dict)):
        lines.append("The helper scores the pairs at checkpoints only.")
    return lines


def preference_chart_options(points: list, base_pct: float | None, palette: dict[str, str],
                             zero: str = "Base") -> dict:
    """Preference accuracy chart (% over step) with step 0's accuracy as a dashed reference line, named `zero`."""
    series_item: dict[str, Any] = {
        "type": "line", "showSymbol": True, "data": points,
        "lineStyle": {"width": 1.5, "color": palette["accent"]},
        "itemStyle": {"color": palette["accent"]},
    }
    if base_pct is not None:
        series_item["markLine"] = {
            "silent": True, "symbol": "none",
            "lineStyle": {"type": "dashed", "color": palette["muted"], "width": 1.5},
            # inside the plot: at the line's end it is cut off at the card's edge
            "label": {"formatter": f"{zero} {base_pct:.1f}%", "color": palette["muted"], "position": "insideEndTop"},
            "data": [{"yAxis": round(base_pct, 2)}],
        }
    y_axis = {"type": "value", "min": 0, "max": 100, **_axis(palette)}
    y_axis["axisLabel"] = {**y_axis["axisLabel"], "formatter": "{value}%"}
    return {
        "animation": False, "backgroundColor": "transparent", "textStyle": {"color": palette["muted"]},
        "grid": {"left": 52, "right": 16, "top": 20, "bottom": 28},
        "tooltip": {"trigger": "axis", "backgroundColor": palette["surface"], "borderColor": palette["border"],
                    "textStyle": {"color": palette["text"]}},
        "xAxis": {"type": "value", "name": "step", "nameLocation": "middle", "nameGap": 22, "min": 0, **_axis(palette)},
        "yAxis": y_axis,
        "series": [series_item],
    }


def helper_view(helper: dict | None, start: dict | None = None) -> dict[str, Any]:
    """The helper's account in words: `{line, tone, icon, error, errors, skipped, result, seconds}` (any may be None).
    A process that has gone while helper.json still says it works is shown as ended, not as busy. `start` as in
    _format_step_list."""
    h = helper if isinstance(helper, dict) else {}
    out: dict[str, Any] = {"line": None, "tone": "info", "icon": "info", "error": None, "errors": [], "skipped": None,
                           "result": None, "seconds": None}
    if not h:
        return out
    state = str(h.get("state") or "").strip().lower()
    word, icon, tone = HELPER_STATUS.get(state, (state.capitalize() or "Unknown", "info", "info"))
    proc = h.get("process") if isinstance(h.get("process"), dict) else {}
    if proc.get("running") is False and state in ("starting", "loading", "idle", "evaluating"):
        word, icon, tone = "Ended without saying so (see helper.log)", "error", "danger"
    bits = []
    cur = h.get("current") if isinstance(h.get("current"), dict) else None
    if cur and state == "evaluating" and isinstance(cur.get("step"), int):
        bits.append(_format_step_list([cur["step"]], start))
        if cur.get("what"):
            bits.append(str(cur["what"]))
    dev = h.get("device")
    out["line"] = (f"Helper ({dev}): " if dev else "Helper: ") + word + (f" ({', '.join(bits)})" if bits else "")
    out["tone"], out["icon"] = tone, icon
    out["error"] = str(h["error"]) if h.get("error") else None
    out["errors"] = [str(e) for e in (h.get("errors") or []) if e]
    skipped = [r for r in (h.get("skipped") or []) if isinstance(r, dict) and isinstance(r.get("step"), int)]
    if skipped:
        why = sorted({str(r["why"]) for r in skipped if r.get("why")})
        out["skipped"] = "Skipped checkpoints: " + _format_step_list(sorted(r["step"] for r in skipped), start) + (
            f" ({'; '.join(why)})" if len(why) == 1 else "")
    out["result"] = HELPER_RESULT.get(str(h.get("result") or ""))
    secs = _num(h.get("evaluating_seconds"))
    out["seconds"] = secs
    return out


def probe_progress_summary(status: dict | None, helper: dict | None,
                           job_dir: str | Path | None = None) -> dict[str, Any] | None:
    """Summarize the evaluation's probes from `status.probes` ({done_steps, last_step, count, seconds, refused}), the
    helper's account and the `<job>/probes/step-*.jsonl` files. Returns None when the run has no probes and no helper
    (a 0.2.0 run, or one with only pairs)."""
    probes = (status or {}).get("probes")
    probes = probes if isinstance(probes, dict) else {}
    helper = helper if isinstance(helper, dict) else {}
    hprobes = helper.get("probes") if isinstance(helper.get("probes"), dict) else {}
    disk_steps = probe_steps(job_dir) if job_dir is not None else []
    if not probes and not helper and not disk_steps:
        return None
    done: set[int] = set(disk_steps)
    for src in (probes.get("done_steps"), hprobes.get("done_steps")):
        if isinstance(src, list):
            for s in src:
                try:
                    done.add(int(s))
                except (TypeError, ValueError):
                    pass
    done_steps = sorted(done)
    count = probes.get("count") if isinstance(probes.get("count"), int) else hprobes.get("count")
    seconds = _num(probes.get("seconds"))
    if seconds is None:
        seconds = _num(hprobes.get("seconds"))
    time_text: str | None = None
    if seconds is not None and seconds >= 0:
        time_text = f"{seconds:.1f} s" if seconds < 60 else fmt_eta(seconds)
    refused = probes.get("refused") if isinstance(probes.get("refused"), int) else hprobes.get("refused")
    start = (status or {}).get("start")
    hv = helper_view(helper, start)
    info = (status or {}).get("probe_info")
    info = info if isinstance(info, dict) else {}
    notes_out: list[str] = []
    if isinstance(info.get("long"), int) and info["long"]:
        n = info["long"]
        notes_out.append(f"{n} probe{' is' if n == 1 else 's are'} too long for the longest sample (data.max_tokens) "
                         f"and {'is' if n == 1 else 'are'} never run.")
    if isinstance(info.get("refused"), dict) and info["refused"]:
        notes_out.append("Probes refused: " + ", ".join(f"{n} {why}" for why, n in info["refused"].items()))
    return {
        "done_steps": done_steps,
        "done_text": _format_step_list(done_steps, start) if done_steps else "None yet",
        "count": count if isinstance(count, int) else None,
        "seconds": seconds,
        "time_text": time_text,
        "not_run": refused if isinstance(refused, int) and refused else None,
        "notes": notes_out,
        "helper_state": str(helper.get("state") or "").strip().lower() or None,
        "helper_line": hv["line"],
        "helper_icon": hv["icon"],
        "helper_tone": hv["tone"],
        "helper_error": hv["error"],
        "helper_errors": hv["errors"],
        "helper_result": hv["result"],
        "helper_seconds": hv["seconds"],
        "skipped_text": hv["skipped"],
    }


def eval_problems(status: dict | None) -> list[str]:
    """`status.eval_errors`: evaluations that failed while the run went on (one line each), newest last."""
    return [str(e) for e in ((status or {}).get("eval_errors") or []) if e]


def error_messages(status: dict | None, last_exit: dict | None, log_text: str = "") -> list[str]:
    """Everything the page should say plainly went wrong: the run's `error`, an export that failed, a logits check that
    did not match, and a start or resume that ended at once (a refused resume leaves no status, only the trainer's
    message in the log)."""
    out: list[str] = []
    st = status or {}
    if st.get("error"):
        out.append(("The run failed: " if st.get("state") == "failed" else "Error: ") + start_view.plain(st["error"]))
    if st.get("export_error"):
        out.append(f"The export did not finish: {st['export_error']}. The PEFT folder is still valid; use the Export "
                   "page to try again.")
    lc = st.get("logits_check")
    if isinstance(lc, dict) and lc.get("passed") is False:
        if check_lines(lc)[0] == EFFECT_TOO_SMALL:
            out.append(EFFECT_TOO_SMALL + " The PEFT folder is still valid.")
        else:
            out.append("The logits check failed: the GGUF adapter does not match the PEFT adapter. The PEFT folder is "
                       "still valid.")
    if best_export_error(st):
        out.append(best_export_error(st))
    if last_exit and last_exit.get("exit_code") not in (0, None) and not last_exit.get("forced"):
        lines = (log_text or "").splitlines()
        marks = [i for i, ln in enumerate(lines) if ln.startswith("--- ")]  # a resume starts a new section
        tail = [ln for ln in lines[(marks[-1] + 1 if marks else 0):] if ln.strip()][-4:]
        what = "The resume" if last_exit.get("mode") == "resume" else "The trainer"
        said = "\n" + start_view.plain("\n".join(tail)) if tail else ""  # (a refused start: only the log says why)
        out.append(f"{what} ended with exit code {last_exit['exit_code']}." + said)
    return out


def notes(status: dict | None) -> list[str]:
    """Quieter facts worth a line: why a run stopped, held-out measurements that were skipped, a missing held-out set."""
    st = status or {}
    out = []
    if st.get("stop_reason"):
        out.append(f"Stopped: {st['stop_reason']}")
    for row in st.get("held_out_errors") or []:
        try:
            out.append(f"Held-out loss skipped at step {int(row[0])}: {row[1]}")
        except (TypeError, ValueError, IndexError):
            out.append(f"Held-out loss skipped: {row}")
    if st.get("held_out_note"):
        out.append(str(st["held_out_note"]))
    return out


def early_stop_text(status: dict | None) -> str:
    """Why a run ended before its planned steps (status.json `early_stopped`); empty when it did not."""
    info = (status or {}).get("early_stopped")
    try:
        step, planned, patience = int(info["step"]), int(info["planned_steps"]), int(info["patience"])
    except (KeyError, TypeError, ValueError):
        return ""
    text = (f"Stopped early at step {step} of {planned} because the held-out loss did not improve in {patience} "
            f"measurement{'' if patience == 1 else 's'}")
    best = info.get("best_step")
    return text + (f"; the best was step {best}." if isinstance(best, int) else ".")


def checkpoint_text(status: dict | None, job_dir: str | Path) -> str:
    """"Checkpoints: step 30 (not on this PC), step 60": what status.json lists plus what is on disk, with a note on
    each one whose folder is not usable here. Empty when the run has no checkpoint at all."""
    rows = checkpoint_rows(status, job_dir)
    if not rows:
        return ""
    return "Checkpoints: " + ", ".join(f"step {r['step']}" + (f" ({r['note']})" if r["note"] else "") for r in rows)


def can_resume(display: str, running: bool, job_dir: Path | None) -> bool:
    """Whether Resume is offered: not while a job of this WebUI runs, nor while a trainer started elsewhere (the command
    line, another WebUI) holds this run's folder."""
    return bool(job_dir) and not running and display in RESUMABLE and has_resume_point(job_dir) \
        and not is_held(job_dir)


# ------------------------------------------------------------------------------------------------------------------
# The page
# ------------------------------------------------------------------------------------------------------------------

def current_target(st) -> Path | None:
    """The run the Monitor shows: the one chosen from the list, else the training job's (running or last), else the
    newest run in the output folder."""
    if st.monitor_job:
        return Path(st.monitor_job)
    job = st.jobs.current_job_dir()
    if job is not None:
        return job
    runs = list_runs(st.output_root())
    return Path(runs[0]["path"]) if runs else None


def build() -> None:
    st = state.get()
    view: dict[str, Any] = {"dir": None, "loss_key": None, "ho_key": None, "pref_key": None, "eval_key": None,
                            "files_key": None, "runs_key": None, "pref_points": [], "pref_base": None}
    with frame("monitor") as look:
        page_title("Monitor", "A run, live. It follows the training job; pick another run below to look at it.")
        # (tick() is below: the button of a finished queued run opens it in the cards under this one)
        refresh_queue = queue_view.queue_card(st, lambda path: open_run(path), fmt_when) if st.runner is not None \
            else (lambda: None)

        empty = ui.column().classes("w-full")
        with empty:
            with card("No run yet", "insights", "Start one on the Train page."):
                button("Open Train", icon="tune", on_click=lambda: ui.navigate.to("/train"))

        live = ui.column().classes("w-full gap-4")
        with live:
            with card("Run", "insights"):
                with ui.row().classes("w-full items-center gap-3"):
                    run_label = ui.label("").classes("rz-title rulz-mono")
                    badge = StatusBadge("none")
                    ui.space()
                    stop_btn = button("Stop", icon="stop")
                    resume_btn = button("Resume", icon="play_arrow", kind="primary")
                    folder_btn = button("Open run folder", icon="folder_open")
                    reuse_btn = button("Use these settings", icon="content_copy").mark("use-shown-run")
                    continue_btn = button("Continue from this run", icon="forward").mark("continue-shown-run")
                continue_hint = ui.label("").classes("rz-hint").mark("continue-hint")
                start_box = ui.column().classes("w-full gap-0").mark("run-start")
                stop_hint = ui.label("Stop asks the trainer to finish the step, save a checkpoint, export and end. "
                                     "It can be resumed.").classes("rz-hint")

            banner = ui.column().classes("w-full gap-2")
            note_box = ui.column().classes("w-full gap-1")

            with card("Progress", "timeline"):
                step_label = ui.label("").classes("text-sm rz-num")
                bar = ui.linear_progress(value=0, show_value=False).props('rounded size=8px aria-label="Training progress"')
                with ui.row().classes("w-full gap-3 items-stretch"):  # one tile with a hint: all stay equally tall
                    metrics = {}
                    for key, label in (("loss", "Loss"), ("avg", "Average loss"), ("held", "Held-out loss"),
                                       ("lr", "Learning rate"), ("grad", "Gradient norm"), ("tps", "Tokens per second"),
                                       ("eta", "Time left")):
                        with ui.column().classes("rz-metric gap-0"):
                            ui.label(label).classes("k")
                            metrics[key] = ui.label("-").classes("v")
                            if key == "held":  # its step on a line of its own: together they do not fit the tile
                                held_step = ui.label("").classes("rz-hint")

            with card("Memory", "memory", "Peak GPU memory against the limit set on the Train page."):
                memory_box = ui.column().classes("w-full gap-1")

            with card("GPUs", "developer_board", "One row per card, from the last step.") as gpu_card:
                balance_box = ui.column().classes("w-full gap-1")
                gpu_scroll = ui.element("div").classes("w-full").style("overflow-x: auto")
            gpu_card.set_visibility(False)

            with ui.row().classes("w-full gap-4 no-wrap items-stretch"):
                with ui.column().classes("flex-1 min-w-0"):
                    with card("Training loss", "show_chart"):
                        chart = ui.echart(chart_options([], look.palette)).classes("w-full").style("height: 240px")
                with ui.column().classes("flex-1 min-w-0"):
                    with card("Held-out loss", "fact_check", "Measured on sessions the run never trains on."):
                        ho_chart = ui.echart(chart_options([], look.palette, symbols=True)).classes("w-full") \
                            .style("height: 240px")
                        ho_hint = ui.label("No held-out loss yet.").classes("rz-hint")

            with card("Evaluation", "fact_check", "Preference accuracy and probe progress.") as eval_card:
                pref_box = ui.column().classes("w-full gap-2")
                with pref_box:
                    pref_summary_label = ui.label("").classes("text-sm rz-num").mark("pref-summary")
                    pref_chart = ui.echart(preference_chart_options([], None, look.palette)).classes("w-full") \
                        .style("height: 220px")
                    pref_extra_box = ui.column().classes("w-full gap-0")
                pref_box.set_visibility(False)
                probe_box = ui.column().classes("w-full gap-1")
            eval_card.set_visibility(False)

            def repaint(_light: bool) -> None:
                chart.options.update(chart_options(chart.options["series"][0]["data"], look.palette))
                chart.update()
                ho_chart.options.update(chart_options(ho_chart.options["series"][0]["data"], look.palette, symbols=True))
                ho_chart.update()
                pref_chart.options.update(preference_chart_options(view["pref_points"], view["pref_base"],
                                                                   look.palette, view.get("pref_zero", "Base")))
                pref_chart.update()

            look.on_change(repaint)

            with card("Data", "dataset"):
                data_label = ui.label("").classes("text-sm rz-num")

            with card("Checkpoints and exports", "inventory_2"):
                files_box = ui.column().classes("w-full gap-1")

            with card("Log", "terminal", f"The last {LOG_LINES} lines of train.log (console.log until it exists)."):
                log_box = ui.element("div").classes("rz-well w-full").style("max-height: 320px; overflow: auto")
                with log_box:
                    log_label = ui.label("")

        with card("Earlier runs", "history", "Run folders with a status.json in the output folder."):
            runs_box = ui.column().classes("w-full gap-1")

        # ----------------------------------------------------------------------------------------------------------
        def open_run(path: str) -> None:
            st.monitor_job = path
            tick()

        def use_settings(path: str | Path, *, continue_from: bool = False) -> None:
            """The Train page with that run's settings; `continue_from`: a new run that starts from its adapter."""
            try:
                st.loaded_notes = presets.use_run(st.form, path, st.output_root(), cwd=st.jobs.cwd,
                                                  llama_cpp_dir=st.settings.effective_llama_cpp_dir(),
                                                  reserved=st.queue.reserved_names(st.output_root()),
                                                  continue_from=continue_from)
            except presets.LoadError as e:
                notify_error(f"The settings were not loaded. {e}")
                return
            st.save_form()
            ui.navigate.to("/train")

        def open_compare() -> None:
            if view["dir"] is not None:
                st.monitor_job = str(view["dir"])  # the Compare page opens on the run shown here
            ui.navigate.to("/compare")

        def write_stop(job_dir: Path) -> None:
            # looked at now, not when the button was pressed: only this run is stopped, never one that came after it
            ours = st.jobs.is_running() and st.jobs.current_job_dir() == job_dir
            if not ours and is_held(job_dir):  # started outside this WebUI: STOP works the same
                request_stop(job_dir)
                view["stopped_here"] = job_dir
                notify_ok("Stop requested. The trainer finishes the step, saves and ends.")
            elif ours and st.jobs.request_stop():
                view["stopped_here"] = job_dir
                notify_ok("Stop requested. The trainer finishes the step, saves and ends.")
            else:
                notify_error("No training job is running.")

        async def do_stop() -> None:
            job_dir = view["dir"]
            if job_dir is None:
                return
            data = st.queue.peek() if st.runner is not None else None
            waiting = waiting_count(data) if data and data["paused"] is None else 0
            if not waiting:
                write_stop(job_dir)
                return
            count = "1 run is" if waiting == 1 else f"{waiting} runs are"
            choice = await choose("Stop this run?", f"{count} waiting in the queue.", STOP_ASKS)
            if choice is None:
                return
            ours = st.jobs.is_running() and st.jobs.current_job_dir() == job_dir
            alive = ours or is_held(job_dir)
            name = Path(job_dir).name
            # the queue hears about it before STOP is written: the run may end at once
            if choice == "pause":
                try:
                    await run.io_bound(st.queue.pause, "stop", name=name)
                except Exception as e:  # noqa: BLE001
                    notify_error(e)
                    # a run of this app pauses the queue by itself when it ends stopped; one from outside does not
                    if not ours:
                        notify_error("Nothing was stopped, because the next queued run would have started. Try again.")
                        return
            elif alive:
                try:
                    await run.io_bound(st.queue.mark_go_on, job_dir)
                except Exception as e:  # noqa: BLE001
                    notify_error(f"{e} The queue will be paused after this run.")
            if alive:
                write_stop(job_dir)
            else:  # it ended while the question was open
                after = ""
                if choice == "pause":
                    after = " The queue is paused."
                    if st.jobs.is_running():
                        after += " Another run is going on now: press Stop again to end it."
                ui.notify(f"{name} had already ended.{after}")
            tick()

        async def do_resume() -> None:
            job_dir = view["dir"]
            if job_dir is None:
                return
            if st.taskscores.is_running() and not await confirm("Task scores is running", TASKSCORES_BUSY,
                                                                ok_label="Resume anyway", primary=False):
                return
            try:
                st.jobs.resume(job_dir)
            except JobError as e:
                notify_error(e)
                return
            st.monitor_job = str(job_dir)
            notify_ok("Resuming from the newest checkpoint.")
            tick()

        def do_folder() -> None:
            if view["dir"] is None or not open_folder(view["dir"]):
                notify_error("That folder is not there any more.")

        stop_btn.on_click(do_stop)
        resume_btn.on_click(do_resume)
        folder_btn.on_click(do_folder)
        reuse_btn.on_click(lambda: use_settings(view["dir"]) if view["dir"] is not None else None)
        continue_btn.on_click(lambda: use_settings(view["dir"], continue_from=True) if view["dir"] is not None
                              else None)

        def path_row(box, label: str, job_dir: Path, rel: str | Path, *, absolute: bool = False) -> None:
            """A line "label: path" with an Open folder button, when the path is safe and inside the run folder."""
            target = None
            if absolute or safe_relative(rel):
                target = run_folder_target(job_dir, Path(rel) if absolute else job_dir / rel)
            with box:
                with ui.row().classes("items-center gap-2 no-wrap"):
                    ui.label(f"{label}: {rel}").classes("text-sm rulz-mono")
                    if target is not None:
                        ui.button(icon="folder_open", on_click=lambda _e, t=target: open_folder(t), color=None) \
                            .props('flat round dense aria-label="Show in the file manager"').classes("rz-icon-btn") \
                            .tooltip("Show in the file manager")

        def toggle_pin(job_dir: Path, step: int, on: bool) -> None:
            pin_and_say(job_dir, step, on)  # first: the next line removes the button that was clicked
            tick()

        def checkpoint_list(job_dir: Path, status: dict | None) -> None:
            """One line per checkpoint on disk: its held-out loss, its marks and Pin / Unpin."""
            pins, why = pins_state(job_dir)
            rows = checkpoint_marks(status, job_dir, pins)
            for r in rows:
                if not r["on_disk"]:
                    continue
                with ui.row().classes("items-center gap-3 no-wrap"):
                    ui.label(f"step {r['step']}").classes("text-sm rz-num w-24")
                    ui.label("not measured" if r["loss"] is None else f"held-out {r['loss']:.4f}") \
                        .classes("text-sm rz-num rulz-muted w-32")
                    with ui.row().classes("items-center gap-2 no-wrap w-32"):
                        if r["best"]:
                            ui.badge("Best", color=None).classes("rz-badge rz-new")
                        if r["pinned"]:
                            ui.badge("Pinned", color=None).classes("rz-badge")
                    if pins is not None:  # unknown pins: no button claims either state
                        button("Unpin" if r["pinned"] else "Pin", icon="push_pin",
                               on_click=lambda _e=None, s=r["step"], on=not r["pinned"]: toggle_pin(job_dir, s, on)) \
                            .props("no-wrap dense").classes("shrink-0").mark(f"pin-{r['step']}")
            if why:
                ui.label(why).classes("text-sm rz-warn")
            note = best_note(status, rows)
            if note:
                ui.label(note).classes("text-sm")

        def fill_files(job_dir: Path, status: dict | None) -> None:
            files_box.clear()
            line = checkpoint_text(status, job_dir)
            exports = list_exports(job_dir)
            tags = export_tags(exports, status, job_dir)
            with files_box:
                if line:
                    ui.label(line).classes("text-sm")
                    checkpoint_list(job_dir, status)
                else:
                    ui.label("No checkpoint yet.").classes("rz-hint")
            for e in exports[:4]:
                with files_box:
                    export_title(e["name"], tags[e["path"]])
                if e["peft"]:
                    path_row(files_box, "PEFT folder", job_dir, e["peft"], absolute=True)
                for g in e["gguf"]:
                    path_row(files_box, "GGUF adapter", job_dir, g, absolute=True)
                with files_box:
                    if e["check"]:
                        for line in check_lines(e["check"]):
                            ui.label(line).classes("text-sm rz-num")
            if not exports and status and isinstance(status.get("exports"), dict):
                for k, rel in status["exports"].items():
                    path_row(files_box, str(k).replace("_", " ").capitalize(), job_dir, rel)

        run_rows: dict[str, dict[str, Any]] = {}  # path -> the row's elements

        def fill_runs(active_dir: Path | None) -> None:
            runs = list_runs(st.output_root())
            running_dir = st.jobs.current_job_dir() if st.jobs.is_running() else None
            started = (st.jobs.record() or {}).get("started") if running_dir is not None else None
            paths = [r["path"] for r in runs]
            if view.get("run_paths") != paths:  # rows are made again only when a run came, went or moved up
                view["run_paths"] = paths
                run_rows.clear()
                runs_box.clear()
                with runs_box:
                    if not runs:
                        ui.label("No runs in the output folder yet.").classes("rz-hint")
                    for r in runs:
                        with ui.row().classes("w-full items-center gap-3"):
                            # in a narrow window the buttons take their own line instead of squeezing the name away
                            with ui.row().classes("items-center gap-3 no-wrap min-w-0").style("flex: 1 1 260px"):
                                ui.label(r["name"]).classes("rulz-mono w-64 ellipsis")
                                cells = run_rows[r["path"]] = {"state": None, "tone": ""}
                                with ui.row().classes("rz-status items-center gap-1 no-wrap w-40") as cells["box"]:
                                    pass
                                cells["step"] = ui.label("").classes("text-sm rz-num w-32")
                                cells["when"] = ui.label("").classes("text-sm rulz-muted w-40")
                            with ui.row().classes("items-center gap-3 ml-auto"):
                                button("Use these settings", icon="content_copy",
                                       on_click=lambda _e=None, p=r["path"]: use_settings(p)) \
                                    .props("no-wrap").classes("shrink-0").mark(f"use-{r['name']}")
                                with ui.element("div").classes("shrink-0") as holder:  # a disabled button shows no tooltip
                                    cells["continue"] = button(
                                        "Continue from this run", icon="forward",
                                        on_click=lambda _e=None, p=r["path"]: use_settings(p, continue_from=True)) \
                                        .props("no-wrap").mark(f"continue-{r['name']}")
                                with holder:
                                    cells["why"] = ui.tooltip("No complete checkpoint to continue from")
                                button("Open", icon="open_in_new",
                                       on_click=lambda _e=None, p=r["path"]: open_run(p)) \
                                    .props("no-wrap").classes("shrink-0")
            for r in runs:
                path = Path(r["path"])
                is_active = running_dir == path
                # a run started outside this WebUI holds its folder's lock: looked at only when it matters
                outside = not is_active and r["state"] in ACTIVE_STATES and is_held(path)
                value = display_state(r["status"], is_active or outside, started if is_active else None)
                cells = run_rows[r["path"]]
                if cells["state"] != value:
                    word, icon, tone = STATUS.get(value, STATUS["none"])
                    cells["box"].classes(remove=cells["tone"], add=tone)
                    cells["box"].clear()
                    with cells["box"]:
                        ui.icon(icon).classes("text-base")
                        ui.label(word)
                    cells.update(state=value, tone=tone)
                cells["step"].set_text(f"step {r['step']} of {r['steps']}")
                cells["when"].set_text(fmt_when(r["updated"]))
                if cells.get("at") != (r["step"], r["updated"]):  # a checkpoint comes with a new status
                    cells["at"] = (r["step"], r["updated"])
                    can = start_view.can_continue(path)
                    cells["continue"].set_enabled(can)
                    cells["why"].props(**{"remove" if not can else "add": "no-parent-event"})

        def tick() -> None:
            refresh_queue()
            job_dir = current_target(st)
            running_job = st.jobs.is_running()
            active = st.jobs.current_job_dir()
            is_active = job_dir is not None and active is not None and Path(job_dir) == active
            running = bool(running_job and is_active)
            if view["dir"] != job_dir:
                view.update(dir=job_dir, loss_key=None, ho_key=None, pref_key=None, eval_key=None, files_key=None,
                            banner_key=None, note_key=None)
            empty.set_visibility(job_dir is None)
            live.set_visibility(job_dir is not None)
            runs_key = (str(st.output_root()), running_job, round(time.time() / 5))
            if view["runs_key"] != runs_key:
                view["runs_key"] = runs_key
                fill_runs(job_dir)
            if job_dir is None:
                return
            status = read_status(job_dir)
            rec = (st.jobs.record() or {}) if is_active else {}
            outside = not running and is_held(job_dir)  # it trains, but this WebUI did not start it
            shown = display_state(status, running or outside, rec.get("started") if running else None)
            run_label.set_text(Path(job_dir).name)
            badge.set(shown)
            stop_btn.set_visibility(running or outside)
            early = "" if shown in BEFORE_TRAINING else early_stop_text(status)  # a resume may yet train on
            stop_hint.set_visibility((running or outside) and not early)  # an ended run has nothing to resume
            resume_btn.set_visibility(can_resume(shown, running_job, job_dir))
            resume_btn.set_enabled(not running_job)
            folder_btn.set_visibility(Path(job_dir).is_dir())
            if view.get("stopped_here") == job_dir and not (running or outside):
                view["stopped_here"] = None  # Stop is gone with the run: the focus it held goes to what follows
                focus_later(resume_btn if resume_btn.visible and resume_btn.enabled else folder_btn)
            can_continue = start_view.can_continue(job_dir)
            continue_btn.set_enabled(can_continue)
            continue_hint.set_visibility(not can_continue)
            continue_hint.set_text("This run has no complete checkpoint to continue from"
                                   + (" yet." if running or outside else "."))
            about = tuple(start_view.about(status))
            if view.get("about_key") != about:
                view["about_key"] = about
                start_box.clear()
                with start_box:
                    for line in about:
                        ui.label(line).classes("text-sm")
            st_ = status or {}
            step_label.set_text(progress_text(status))
            bar.set_value(progress_fraction(status))
            held = last_held_out(status)
            metrics["loss"].set_text(fmt_num(st_.get("loss")))
            metrics["avg"].set_text(fmt_num(st_.get("avg_loss")))
            metrics["held"].set_text(f"{held[1]:.4f}" if held else "-")
            held_step.set_text(f"at step {held[0]}" if held else "")
            held_step.set_visibility(bool(held))
            metrics["lr"].set_text(fmt_lr(st_.get("lr")))
            metrics["grad"].set_text(fmt_num(st_.get("grad_norm"), 3))
            metrics["tps"].set_text(f"{float(st_['tokens_per_s']):.0f}" if st_.get("tokens_per_s") else "-")
            metrics["eta"].set_text(fmt_eta(st_.get("eta_seconds")) if shown in ACTIVE_STATES else "-")
            # memory
            rows = memory_lines(status)
            if view.get("mem_key") != rows:
                view["mem_key"] = rows
                memory_box.clear()
                with memory_box:
                    if not rows:
                        ui.label("No GPU memory figures yet (they appear once the model is loaded and a step has "
                                 "run).").classes("rz-hint")
                    for label, value in rows:
                        ui.label(f"{label}: {value}").classes("text-sm rz-num")
            # one row per card (two-card runs only; a one-card run has the Memory card)
            table, bal = card_table(status), balance_lines(status)
            gpu_key = (gpus_title(status), repr(table), tuple(bal))
            if view.get("gpu_key") != gpu_key:
                view["gpu_key"] = gpu_key
                gpu_card.set_visibility(len(table) > 1)
                balance_box.clear()
                gpu_scroll.clear()
                if len(table) > 1:
                    with balance_box:
                        if gpus_title(status):
                            ui.label(f"Mode: {gpus_title(status)}").classes("text-sm")
                        for line in bal:
                            ui.label(line).classes("text-sm rz-num")
                    with gpu_scroll:
                        with ui.element("div").style(f"display: grid; grid-template-columns: repeat({len(CARD_COLUMNS)}, "
                                                     "auto); gap: 4px 20px; align-items: baseline"):
                            for col in CARD_COLUMNS:
                                ui.label(col).classes("rz-hint")
                            for row in table:
                                for col in CARD_COLUMNS:
                                    ui.label(row[col]).classes("text-sm rz-num")
            # charts
            losses = st_.get("losses") or []
            loss_key = (len(losses), losses[-1][0] if losses else None)
            if view["loss_key"] != loss_key:
                view["loss_key"] = loss_key
                chart.options["series"][0]["data"] = losses
                chart.update()
            ho = st_.get("held_out") or []
            ho_key = (len(ho), ho[-1][0] if ho else None)
            if view["ho_key"] != ho_key:
                view["ho_key"] = ho_key
                ho_chart.options["series"][0]["data"] = ho
                ho_chart.update()
                ho_hint.set_visibility(not ho)
            # evaluation: preference accuracy + probes + helper
            pref_pts, pref_base, pref_latest = preference_data(status)
            helper = read_helper(job_dir, status)
            probe_info = probe_progress_summary(status, helper, job_dir)
            pref_lines = preference_extra(status)
            problems = eval_problems(status)
            paused = _num(st_.get("eval_seconds"))
            has_eval = bool(pref_pts or probe_info or problems or pref_lines)
            eval_card.set_visibility(has_eval)
            zero = "Start" if st_.get("start") else "Base"  # the adapter the run started from, or the base model
            pref_key = (repr(pref_pts), pref_base, tuple(pref_lines), zero)
            if view["pref_key"] != pref_key:
                view["pref_key"] = pref_key
                view["pref_points"] = pref_pts
                view["pref_base"] = pref_base
                pref_box.set_visibility(bool(pref_pts or pref_lines))
                pref_extra_box.clear()
                with pref_extra_box:
                    for line in pref_lines:
                        ui.label(line).classes("rz-hint")
                if pref_pts and pref_latest is not None:
                    bits = [f"Preference accuracy: {pref_latest['accuracy_pct']:.1f}% (step {pref_latest['step']})"]
                    if pref_base is not None and pref_latest["step"] != 0:
                        bits.append(f"at step 0 {pref_base:.1f}% ({keep.zero_name(st_)})" if st_.get("start") else
                                    f"base {pref_base:.1f}%")
                    if pref_latest.get("margin") is not None:
                        bits.append(f"margin {pref_latest['margin']:.3f}")
                    if pref_latest.get("n") is not None:
                        bits.append(f"{pref_latest['n']} pairs")
                    pref_summary_label.set_text(", ".join(bits))
                    view["pref_zero"] = zero
                    pref_chart.options.update(preference_chart_options(pref_pts, pref_base, look.palette, zero))
                    pref_chart.update()
                pref_summary_label.set_visibility(bool(pref_pts))
                pref_chart.set_visibility(bool(pref_pts))
            eval_key = repr((probe_info, problems, paused))
            if view["eval_key"] != eval_key:
                view["eval_key"] = eval_key
                probe_box.clear()
                with probe_box:
                    if probe_info is not None:
                        if probe_info["helper_line"]:
                            with ui.row().classes(
                                f"rz-status items-center gap-1 no-wrap {probe_info['helper_tone']}"
                            ):
                                ui.icon(probe_info["helper_icon"]).classes("text-base")
                                ui.label(probe_info["helper_line"])
                        if probe_info["helper_error"]:
                            ui.label(f"Helper error: {probe_info['helper_error']}").classes("text-sm rz-err")
                        for msg in probe_info["helper_errors"]:
                            ui.label(f"Helper: {msg}").classes("text-sm rz-warn")
                        if probe_info["helper_result"]:
                            ui.label(probe_info["helper_result"]).classes("rz-hint")
                        ui.label(f"Probes done: {probe_info['done_text']}").classes("text-sm rz-num")
                        meta_bits = []
                        if probe_info["count"] is not None:
                            meta_bits.append(f"{probe_info['count']} probes")
                        if probe_info["not_run"]:
                            meta_bits.append(f"{probe_info['not_run']} not run (too long or out of memory)")
                        if probe_info["time_text"]:
                            meta_bits.append(f"Probes time: {probe_info['time_text']}")
                        if meta_bits:
                            ui.label("; ".join(meta_bits)).classes("text-sm rulz-muted rz-num")
                        for msg in probe_info["notes"]:
                            ui.label(msg).classes("rz-hint")
                        if probe_info["skipped_text"]:
                            ui.label(probe_info["skipped_text"]).classes("rz-hint")
                    if paused:
                        ui.label(f"The run paused for evaluation: {fmt_eta(paused) if paused >= 60 else f'{paused:.1f} s'}"
                                 ).classes("text-sm rulz-muted rz-num")
                    for msg in problems:
                        ui.label(f"Evaluation problem (the run went on): {msg}").classes("text-sm rz-warn")
                    if probe_info is not None and probe_info["done_steps"]:
                        with ui.row().classes("items-center gap-2 pt-1"):
                            button("Open Compare", icon="compare", on_click=open_compare).mark("open-compare")
            # data
            data = st_.get("data") or {}
            data_label.set_text(
                f"{st_.get('train_samples', data.get('train', '-'))} training samples, "
                f"{st_.get('held_out_samples', data.get('held_out', '-'))} held out; "
                f"{(data.get('turns') or {}).get('trained', '-')} assistant turns trained"
                if data else "The data report appears once the trainer has read the files.")
            # problems and notes
            console_text = tail_lines(Path(job_dir) / CONSOLE_FILE, LOG_LINES)
            log_text = tail_lines(Path(job_dir) / LOG_FILE, LOG_LINES) or console_text  # train.log is the trainer's own
            last_exit = st.jobs.last_exit() if is_active and not outside else None
            banner_msgs = tuple(error_messages(status, last_exit, console_text or log_text))
            if view.get("banner_key") != banner_msgs:  # rebuilt only when a message changed, not every second
                view["banner_key"] = banner_msgs
                banner.clear()
                banner.set_visibility(bool(banner_msgs))  # an empty column would still take a gap
                with banner:
                    for msg in banner_msgs:
                        with ui.row().classes("rz-banner items-start gap-2 no-wrap w-full").style(
                                "background: var(--rz-danger-bg); border: 1px solid var(--rz-danger-border)"):
                            ui.icon("error").classes("rz-err")
                            ui.label(msg).classes("text-sm rz-err whitespace-pre-line")
            note_msgs = tuple(notes(status))
            if view.get("note_key") != (early, note_msgs):
                view["note_key"] = (early, note_msgs)
                note_box.clear()
                note_box.set_visibility(bool(early or note_msgs))
                with note_box:
                    if early:
                        with ui.row().classes("rz-banner info items-start gap-2 no-wrap w-full"):
                            ui.icon("flag").classes("text-base")
                            ui.label(early).classes("text-sm")
                    for msg in note_msgs:
                        ui.label(msg).classes("rz-hint")
            # files and log
            pins, pins_why = pins_state(job_dir)
            files_key = (str(job_dir), tuple(st_.get("checkpoints") or []), tuple(list_checkpoints(job_dir)),
                         repr(st_.get("exports")), repr(st_.get("held_out")), repr(st_.get("best_export")),
                         None if pins is None else tuple(sorted(pins)), pins_why,
                         repr(st_.get("logits_check")), shown)
            if view["files_key"] != files_key:
                view["files_key"] = files_key
                fill_files(Path(job_dir), status)
            if view.get("log") != log_text:
                view["log"] = log_text
                log_label.set_text(log_text or "No log yet.")
                log_label.style("white-space: pre-wrap; font-family: monospace; font-size: 12px")

        tick()
        ui.timer(1.0, tick)
