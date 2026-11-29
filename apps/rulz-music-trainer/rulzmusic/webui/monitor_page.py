"""Monitor: the live view of a run from its status.json (read every second), and the list of earlier runs."""
from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

from nicegui import background_tasks, run, ui

from . import state
from .frame import StatusBadge, confirm, frame, notify_ok, open_folder
from .jobs import (ACTIVE_STATES, LOG_FILE, display_state, list_runs, read_status, request_stop, run_folder_target,
                   tail_lines)
from .player import audio_player
from .theme import button
from .widgets import card, page_title


RUNS_SCAN_SECONDS = 5.0  # the run list is scanned (off the event loop) at most this often


def fmt_eta(seconds) -> str:
    if seconds is None:
        return "-"
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds} s"
    if seconds < 3600:
        return f"{seconds // 60} min {seconds % 60:02d} s"
    return f"{seconds // 3600} h {(seconds % 3600) // 60:02d} min"


def fmt_loss(value) -> str:
    return "-" if value is None else f"{float(value):.4f}"


def chart_options(losses: list, palette: dict[str, str]) -> dict:
    """The loss chart: a thin accent line, grid lines in the border colour."""
    axis = {"axisLine": {"lineStyle": {"color": palette["border"]}}, "axisLabel": {"color": palette["faint"]},
            "splitLine": {"lineStyle": {"color": palette["border"]}}, "nameTextStyle": {"color": palette["muted"]}}
    return {
        "animation": False, "backgroundColor": "transparent", "textStyle": {"color": palette["muted"]},
        "grid": {"left": 52, "right": 16, "top": 16, "bottom": 28},
        "tooltip": {"trigger": "axis", "backgroundColor": palette["surface"], "borderColor": palette["border"],
                    "textStyle": {"color": palette["text"]}},
        "xAxis": {"type": "value", "name": "step", "nameLocation": "middle", "nameGap": 22, "min": 0, **axis},
        "yAxis": {"type": "value", "scale": True, **axis},
        "series": [{"type": "line", "showSymbol": False, "data": losses, "lineStyle": {"width": 1.5, "color": palette["accent"]},
                    "itemStyle": {"color": palette["accent"]}}],
    }


def fmt_when(ts) -> str:
    try:
        return datetime.fromtimestamp(float(ts)).strftime("%Y-%m-%d %H:%M")
    except (TypeError, ValueError, OSError):
        return ""


def build() -> None:
    st = state.get()
    view: dict = {"dir": None, "samples_built": set(), "step_cards": {}, "chart_key": None, "cp_key": None,
                  "runs_key": None, "log": None, "samples_busy": False, "runs": None, "runs_at": float("-inf"),
                  "runs_busy": False}

    def selected() -> Path | None:
        if st.monitor_job:
            return Path(st.monitor_job)
        current = st.jobs.current_job_dir()
        if current is not None:
            return current
        runs = view["runs"]  # no job of this install: the newest run folder (from the last scan)
        return Path(runs[0]["path"]) if runs else None

    with frame("monitor") as look:
        with ui.row().classes("w-full items-center gap-3"):
            ui.label("Monitor").classes("rz-page-title")
            job_name = ui.label("").classes("rz-title rulz-mono")
            badge = StatusBadge("none")
            ui.space()
            back_btn = button("Back to the current run", icon="arrow_back")
            open_btn = button("Open folder", icon="folder_open")
            stop_btn = button("Stop", icon="stop", kind="primary")
            stop_btn.set_visibility(False)

        empty = ui.column().classes("w-full")
        with empty:
            with card("No run yet", "insights", "Start one on the Train page, or use the Wizard."):
                with ui.row().classes("gap-2"):
                    button("Open the Wizard", icon="auto_fix_high", on_click=lambda: ui.navigate.to("/wizard"))
                    button("Open Train", icon="tune", on_click=lambda: ui.navigate.to("/train"))

        live = ui.column().classes("w-full gap-4")
        with live:
            error_box = ui.row().classes("rz-banner items-center gap-2 no-wrap w-full").style(
                "background: var(--rz-danger-bg); border: 1px solid var(--rz-danger-border)")
            with error_box:
                ui.icon("error").classes("rz-err")
                error_label = ui.label("").classes("text-sm rz-err")
            error_box.set_visibility(False)

            with card("Progress", "timeline"):
                step_label = ui.label("").classes("text-sm rz-num")
                bar = ui.linear_progress(value=0, show_value=False).props("rounded size=8px")
                with ui.row().classes("w-full gap-3"):
                    metrics = {}
                    for key, label in (("loss", "Loss"), ("avg", "Average loss"), ("lr", "Learning rate"),
                                       ("eta", "Time left"), ("vram", "Peak VRAM")):
                        with ui.column().classes("rz-metric gap-0"):
                            ui.label(label).classes("k")
                            metrics[key] = ui.label("-").classes("v")

            with card("Loss", "show_chart"):
                chart = ui.echart(chart_options([], look.palette)).classes("w-full").style("height: 260px")
                look.on_change(lambda _: (chart.options.update(chart_options(chart.options["series"][0]["data"], look.palette)),
                                          chart.update()))

            with card("Samples", "music_note", "Renders during the run, newest step first."):
                samples_box = ui.column().classes("w-full gap-3")
                samples_hint = ui.label("No samples yet.").classes("rz-hint")

            with card("Checkpoints and exports", "inventory_2"):
                files_box = ui.column().classes("w-full gap-1")

            with card("Log", "terminal", "The last 200 lines of train.log."):
                log_box = ui.element("div").classes("rz-well w-full").style("max-height: 320px; overflow: auto")
                with log_box:
                    log_label = ui.label("")

        with card("Earlier runs", "history", "Run folders with a status.json in the output folder. Open one to look at it (read-only)."):
            runs_box = ui.column().classes("w-full gap-1")

        # ------------------------------------------------------------------------------------------------------
        def reset_view(job_dir: Path | None) -> None:
            view.update(dir=job_dir, samples_built=set(), step_cards={}, chart_key=None, cp_key=None, log=None)
            samples_box.clear()
            samples_hint.set_visibility(True)
            files_box.clear()
            log_label.set_text("")
            chart.options["series"][0]["data"] = []
            chart.update()

        def is_current(job_dir: Path | None) -> bool:
            cur = st.jobs.current_job_dir()
            return bool(job_dir and cur and Path(job_dir).resolve() == Path(cur).resolve() and st.jobs.is_running())

        async def sync_samples(job_dir: Path, status: dict) -> None:
            samples = [s for s in (status.get("samples") or []) if isinstance(s, dict)]
            for s in sorted(samples, key=lambda s: (s.get("step", 0), str(s.get("name", "")))):
                key = (s.get("step"), s.get("name"))
                if key in view["samples_built"]:
                    continue
                wav = job_dir / str(s.get("path", ""))
                if not wav.is_file():
                    continue
                try:
                    wav.resolve().relative_to(job_dir.resolve())
                except ValueError:
                    continue
                view["samples_built"].add(key)
                samples_hint.set_visibility(False)
                step = s.get("step")
                card_el = view["step_cards"].get(step)
                if card_el is None:
                    with samples_box:
                        card_el = ui.column().classes("rz-step-card gap-2")
                        with card_el:
                            ui.label(f"Step {step}" + (" (before training)" if step == 0 else "")).classes("rz-card-title rz-num")
                    card_el.move(samples_box, target_index=0)
                    view["step_cards"][step] = card_el
                with card_el:
                    with ui.row().classes("w-full items-center no-wrap gap-3"):
                        ui.label(str(s.get("name"))).classes("rz-sample-name rulz-mono")
                        with ui.element("div").classes("flex-1"):
                            await audio_player(job_dir, wav)

        def sync_files(job_dir: Path, status: dict) -> None:
            cps = [str(c) for c in (status.get("checkpoints") or [])]
            exports = status.get("exports") if isinstance(status.get("exports"), dict) else {}
            key = (tuple(cps), tuple(sorted((str(k), str(v)) for k, v in exports.items())))
            if key == view["cp_key"]:
                return
            view["cp_key"] = key
            files_box.clear()
            with files_box:
                if not cps and not exports:
                    ui.label("None yet.").classes("rz-hint")
                for rel in cps:
                    with ui.row().classes("w-full items-center gap-2 no-wrap"):
                        ui.icon("save").classes("rz-ic-muted")
                        ui.label(rel).classes("rulz-mono text-sm flex-1")
                        button("Open folder", icon="folder_open",
                               on_click=lambda r=rel: open_path(job_dir, job_dir / r)).props("dense")
                for kind, rel in exports.items():
                    if not rel:
                        continue
                    target = job_dir / str(rel)
                    with ui.row().classes("w-full items-center gap-2 no-wrap"):
                        ui.icon("inventory_2").classes("rz-ic-muted")
                        ui.label(f"{'LoRA' if kind == 'lora' else 'PEFT folder' if kind == 'peft_folder' else kind}: {rel}") \
                            .classes("rulz-mono text-sm flex-1")
                        button("Open folder", icon="folder_open",
                               on_click=lambda t=target: open_path(job_dir, t)).props("dense")

        def open_path(job_dir: Path, path: Path) -> None:
            """Open a folder of the run in the file manager. The paths in status.json come from the run folder, which
            anyone can have planted: only a folder inside the run folder is opened (a file opens its folder)."""
            target = run_folder_target(job_dir, path)
            if target is None or not open_folder(target):
                ui.notify("Could not open the folder.")

        async def scan_runs(root: Path) -> None:
            try:
                view["runs"] = await run.io_bound(list_runs, root)
            except Exception:  # noqa: BLE001 - the next scan tries again
                pass
            finally:
                view["runs_busy"] = False
                view["runs_at"] = time.monotonic()
            try:
                tick()  # show the result now rather than at the next second
            except Exception:  # noqa: BLE001 - the client may be gone
                pass

        def sync_runs() -> None:
            if not view["runs_busy"] and time.monotonic() - view["runs_at"] >= RUNS_SCAN_SECONDS:
                view["runs_busy"] = True
                background_tasks.create(scan_runs(st.output_root()), name="monitor-runs")
            runs = view["runs"]
            if runs is None:  # the first scan has not come back yet
                return
            key = tuple((r["name"], r["state"], r["step"]) for r in runs) + (str(view["dir"]),)
            if key == view["runs_key"]:
                return
            view["runs_key"] = key
            runs_box.clear()
            with runs_box:
                if not runs:
                    ui.label("No earlier runs in " + str(st.output_root())).classes("rz-hint")
                for r in runs:
                    with ui.row().classes("w-full items-center gap-3 no-wrap"):
                        ui.label(r["name"]).classes("rulz-mono text-sm w-56 ellipsis")
                        StatusBadge("interrupted" if r["state"] in ACTIVE_STATES else r["state"] or "none")
                        ui.label(f"{r['step']} / {r['steps']}" if r["steps"] else "").classes("rz-num rulz-muted text-sm w-24")
                        ui.label(fmt_when(r["updated"])).classes("rz-num rulz-muted text-sm flex-1")
                        if str(Path(r["path"])) != str(view["dir"]):
                            button("Open", icon="visibility", on_click=lambda p=r["path"]: open_run(p)).props("dense")

        def open_run(path: str) -> None:
            st.monitor_job = path
            tick()

        def back_to_current() -> None:
            st.monitor_job = ""
            tick()

        async def stop() -> None:
            job_dir = view["dir"]
            if job_dir is None or not is_current(job_dir):
                return
            if await confirm("Stop this run?", "The trainer saves a checkpoint and exports the LoRA first, then ends. "
                             "That can take a minute.", ok_label="Stop and save"):
                request_stop(job_dir)
                notify_ok("Stop requested: the trainer saves a checkpoint and exports first.")

        # ------------------------------------------------------------------------------------------------------
        def tick() -> None:
            job_dir = selected()
            if job_dir != view["dir"]:
                reset_view(job_dir)
            has = job_dir is not None
            empty.set_visibility(not has)
            live.set_visibility(has)
            open_btn.set_visibility(has)
            current_dir = st.jobs.current_job_dir()
            back_btn.set_visibility(bool(st.monitor_job and current_dir and Path(st.monitor_job) != Path(current_dir)))
            if has:
                job_name.set_text(job_dir.name)
                status = read_status(job_dir)
                running = is_current(job_dir)
                name = display_state(status, running)
                badge.set(name)
                stop_btn.set_visibility(running and name in ACTIVE_STATES)
                if status:
                    update_progress(status, name)
                    sync_chart(status)
                    if not view["samples_busy"] and len(view["samples_built"]) < len(status.get("samples") or []):
                        view["samples_busy"] = True
                        background_tasks.create(run_samples(job_dir, status), name="monitor-samples")
                    sync_files(job_dir, status)
                else:
                    step_label.set_text("Waiting for the trainer to write its first status...")
                    bar.set_value(0)
                text = tail_lines(job_dir / LOG_FILE, 200)
                if text != view["log"]:
                    view["log"] = text
                    log_label.set_text(text)
                    if ui.context.client.has_socket_connection:
                        ui.run_javascript(f"const e = getHtmlElement({log_box.id}); if (e) e.scrollTop = e.scrollHeight;")
            else:
                stop_btn.set_visibility(False)
            sync_runs()

        async def run_samples(job_dir: Path, status: dict) -> None:
            try:
                await sync_samples(job_dir, status)
            except Exception:  # noqa: BLE001 - a deleted client or a vanished file must not kill the timer
                pass
            finally:
                view["samples_busy"] = False

        def update_progress(status: dict, name: str) -> None:
            step, steps = int(status.get("step") or 0), int(status.get("steps") or 0)
            enc = status.get("encode") if isinstance(status.get("encode"), dict) else {}
            if name == "encoding" and enc.get("total"):
                step_label.set_text(f"Encoding songs: {enc.get('done', 0)} of {enc['total']}")
                bar.set_value(min(1.0, enc.get("done", 0) / enc["total"]))
            else:
                step_label.set_text(f"Step {step} of {steps}" if steps else "Step -")
                bar.set_value(min(1.0, step / steps) if steps else 0)
            metrics["loss"].set_text(fmt_loss(status.get("loss")))
            metrics["avg"].set_text(fmt_loss(status.get("avg_loss")))
            lr = status.get("lr")
            metrics["lr"].set_text("-" if lr is None else f"{float(lr):.2e}")
            metrics["eta"].set_text(fmt_eta(status.get("eta_seconds")) if name in ACTIVE_STATES else "-")
            vram = status.get("peak_vram_gb")
            metrics["vram"].set_text("-" if vram is None else f"{float(vram):.1f} GB")
            error = status.get("error")
            error_box.set_visibility(bool(error))
            if error:
                error_label.set_text(str(error))

        def sync_chart(status: dict) -> None:
            losses = status.get("losses") if isinstance(status.get("losses"), list) else []
            key = (len(losses), losses[-1] if losses else None)
            if key == view["chart_key"]:
                return
            view["chart_key"] = key
            chart.options["series"][0]["data"] = losses
            chart.update()

        back_btn.on_click(back_to_current)
        open_btn.on_click(lambda: open_path(view["dir"], view["dir"]) if view["dir"] else None)
        stop_btn.on_click(stop)
        tick()
        ui.timer(1.0, tick)
