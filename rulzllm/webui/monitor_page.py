"""Monitor page: one run, live. Reads `<run>/status.json` (written by rulzllm.train) and `train.log`.

State badge (word and icon), progress, train-loss and held-out charts, tokens per second, memory as numbers against the
limit, time left, the log tail, **Stop** (writes STOP: the trainer finishes the step, saves, exports and ends),
**Resume** for a stopped, failed or interrupted run (`--resume`), checkpoints and exports, and the earlier runs.

The helpers at the top are pure (no NiceGUI elements), so the tests call them with a status dict.
"""
from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Any

from nicegui import ui

from . import state
from .export_page import check_lines, checkpoint_rows
from .frame import STATUS, StatusBadge, frame, notify_error, notify_ok, open_folder
from .jobs import (ACTIVE_STATES, CONSOLE_FILE, LOG_FILE, JobError, display_state, list_checkpoints, list_exports, list_runs, read_status,
                   run_folder_target, safe_relative, tail_lines)
from .theme import button
from .train_page import card_label, memory_text, mode_name
from .widgets import card, page_title

LOG_LINES = 200
RESUMABLE = ("stopped", "failed", "interrupted")
ROLE_TEXT = {"primary": "Primary", "replica": "Copy", "split": "Split part"}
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


def error_messages(status: dict | None, last_exit: dict | None, log_text: str = "") -> list[str]:
    """Everything the page should say plainly went wrong: the run's `error`, an export that failed, a logits check that
    did not match, and a start or resume that ended at once (a refused resume leaves no status, only the trainer's
    message in the log)."""
    out: list[str] = []
    st = status or {}
    if st.get("error"):
        out.append(("The run failed: " if st.get("state") == "failed" else "Error: ") + str(st["error"]))
    if st.get("export_error"):
        out.append(f"The export did not finish: {st['export_error']}. The PEFT folder is still valid; use the Export "
                   "page to try again.")
    lc = st.get("logits_check")
    if isinstance(lc, dict) and lc.get("passed") is False:
        out.append("The logits check failed: the GGUF adapter does not match the PEFT adapter. The PEFT folder is "
                   "still valid.")
    if last_exit and last_exit.get("exit_code") not in (0, None):
        lines = (log_text or "").splitlines()
        marks = [i for i, ln in enumerate(lines) if ln.startswith("--- ")]  # a resume starts a new section
        tail = [ln for ln in lines[(marks[-1] + 1 if marks else 0):] if ln.strip()][-4:]
        what = "The resume" if last_exit.get("mode") == "resume" else "The trainer"
        out.append(f"{what} ended with exit code {last_exit['exit_code']}." + ("\n" + "\n".join(tail) if tail else ""))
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


def checkpoint_text(status: dict | None, job_dir: str | Path) -> str:
    """"Checkpoints: step 30 (not on this PC), step 60": what status.json lists plus what is on disk, with a note on
    each one whose folder is not usable here. Empty when the run has no checkpoint at all."""
    rows = checkpoint_rows(status, job_dir)
    if not rows:
        return ""
    return "Checkpoints: " + ", ".join(f"step {r['step']}" + (f" ({r['note']})" if r["note"] else "") for r in rows)


def can_resume(display: str, running: bool, job_dir: Path | None) -> bool:
    return bool(job_dir) and not running and display in RESUMABLE and bool(list_checkpoints(job_dir))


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
    view: dict[str, Any] = {"dir": None, "loss_key": None, "ho_key": None, "files_key": None, "runs_key": None}
    with frame("monitor") as look:
        page_title("Monitor", "A run, live. It follows the training job; pick another run below to look at it.")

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
                stop_hint = ui.label("Stop asks the trainer to finish the step, save a checkpoint, export and end. "
                                     "It can be resumed.").classes("rz-hint")

            banner = ui.column().classes("w-full gap-2")
            note_box = ui.column().classes("w-full gap-1")

            with card("Progress", "timeline"):
                step_label = ui.label("").classes("text-sm rz-num")
                bar = ui.linear_progress(value=0, show_value=False).props("rounded size=8px")
                with ui.row().classes("w-full gap-3"):
                    metrics = {}
                    for key, label in (("loss", "Loss"), ("avg", "Average loss"), ("held", "Held-out loss"),
                                       ("lr", "Learning rate"), ("grad", "Gradient norm"), ("tps", "Tokens per second"),
                                       ("eta", "Time left")):
                        with ui.column().classes("rz-metric gap-0"):
                            ui.label(label).classes("k")
                            metrics[key] = ui.label("-").classes("v")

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

            def repaint(_light: bool) -> None:
                chart.options.update(chart_options(chart.options["series"][0]["data"], look.palette))
                chart.update()
                ho_chart.options.update(chart_options(ho_chart.options["series"][0]["data"], look.palette, symbols=True))
                ho_chart.update()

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

        def do_stop() -> None:
            if st.jobs.request_stop():
                notify_ok("Stop requested. The trainer finishes the step, saves and ends.")
            else:
                notify_error("No training job is running.")

        def do_resume() -> None:
            job_dir = view["dir"]
            if job_dir is None:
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
                            .props("flat round dense").classes("rz-icon-btn").tooltip("Show in the file manager")

        def fill_files(job_dir: Path, status: dict | None) -> None:
            files_box.clear()
            line = checkpoint_text(status, job_dir)
            exports = list_exports(job_dir)
            with files_box:
                if line:
                    ui.label(line).classes("text-sm")
                else:
                    ui.label("No checkpoint yet.").classes("rz-hint")
            for e in exports[:4]:
                with files_box:
                    ui.label(e["name"]).classes("rz-card-title")
                if e["peft"]:
                    path_row(files_box, "PEFT folder", job_dir, e["peft"], absolute=True)
                for g in e["gguf"]:
                    path_row(files_box, "GGUF adapter", job_dir, g, absolute=True)
                with files_box:
                    if e["check"]:
                        for line in check_lines(e["check"]):
                            ui.label(line).classes("text-sm rz-num")
            if not exports and status and status.get("exports"):
                for k, rel in status["exports"].items():
                    path_row(files_box, str(k).replace("_", " ").capitalize(), job_dir, rel)

        def fill_runs(active_dir: Path | None) -> None:
            runs = list_runs(st.output_root())
            runs_box.clear()
            with runs_box:
                if not runs:
                    ui.label("No runs in the output folder yet.").classes("rz-hint")
                for r in runs:
                    path = Path(r["path"])
                    is_active = st.jobs.is_running() and st.jobs.current_job_dir() == path
                    value = display_state(read_status(path), is_active, (st.jobs.record() or {}).get("started")
                                          if is_active else None)
                    with ui.row().classes("w-full items-center gap-3 no-wrap"):
                        ui.label(r["name"]).classes("rulz-mono w-64 ellipsis")
                        word, icon, tone = STATUS.get(value, STATUS["none"])
                        with ui.row().classes(f"rz-status items-center gap-1 no-wrap {tone} w-40"):
                            ui.icon(icon).classes("text-base")
                            ui.label(word)
                        ui.label(f"step {r['step']} of {r['steps']}").classes("text-sm rz-num w-32")
                        ui.label(fmt_when(r["updated"])).classes("text-sm rulz-muted w-40")
                        ui.space()
                        button("Open", icon="open_in_new", on_click=lambda _e=None, p=r["path"]: open_run(p))

        def tick() -> None:
            job_dir = current_target(st)
            running_job = st.jobs.is_running()
            active = st.jobs.current_job_dir()
            is_active = job_dir is not None and active is not None and Path(job_dir) == active
            running = bool(running_job and is_active)
            if view["dir"] != job_dir:
                view.update(dir=job_dir, loss_key=None, ho_key=None, files_key=None)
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
            shown = display_state(status, running, rec.get("started") if running else None)
            run_label.set_text(Path(job_dir).name)
            badge.set(shown)
            stop_btn.set_visibility(running)
            stop_hint.set_visibility(running)
            resume_btn.set_visibility(can_resume(shown, running_job, job_dir))
            resume_btn.set_enabled(not running_job)
            folder_btn.set_visibility(Path(job_dir).is_dir())
            st_ = status or {}
            step_label.set_text(progress_text(status))
            bar.set_value(progress_fraction(status))
            held = last_held_out(status)
            metrics["loss"].set_text(fmt_num(st_.get("loss")))
            metrics["avg"].set_text(fmt_num(st_.get("avg_loss")))
            metrics["held"].set_text(f"{held[1]:.4f} (step {held[0]})" if held else "-")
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
            last_exit = st.jobs.last_exit() if is_active else None
            banner.clear()
            with banner:
                for msg in error_messages(status, last_exit, console_text or log_text):
                    with ui.row().classes("rz-banner items-start gap-2 no-wrap w-full").style(
                            "background: var(--rz-danger-bg); border: 1px solid var(--rz-danger-border)"):
                        ui.icon("error").classes("rz-err")
                        ui.label(msg).classes("text-sm rz-err whitespace-pre-line")
            note_box.clear()
            with note_box:
                for msg in notes(status):
                    ui.label(msg).classes("rz-hint")
            # files and log
            files_key = (str(job_dir), tuple(st_.get("checkpoints") or []), tuple(list_checkpoints(job_dir)),
                         repr(st_.get("exports")),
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
