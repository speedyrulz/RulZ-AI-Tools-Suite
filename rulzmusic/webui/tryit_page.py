"""Try it: render your own prompts with one of a run's checkpoints, at one or several strengths (a strength sweep),
next to the base model, and save a ComfyUI workflow at the strength you liked. The renders run as a GPU job
(rulzmusic.tryit) and stay in `<run>/tryit/<time>/`."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from nicegui import run, ui

from .. import tryit
from . import audio, state
from .frame import StatusBadge, frame, notify_error, notify_ok
from .jobs import JobError, list_runs, read_status, tryit_job_dir
from .player import audio_player
from .theme import button
from .widgets import card, page_title

SWEEP = "0.5, 0.75, 1, 1.25"
MAX_PROMPT_ROWS = 4
JOBS_SHOWN = 8


# ----------------------------------------------------------------------------------------------------------------
# Helpers (no NiceGUI: the tests call them)
# ----------------------------------------------------------------------------------------------------------------

def try_runs(output_root: str | Path) -> list[dict]:
    """Runs of this computer with at least one checkpoint: [{"name", "path", "steps"}], newest first. Fine-tunes
    are left out (they keep no checkpoints)."""
    out = []
    for r in list_runs(output_root):
        steps = tryit.checkpoints(r["path"])
        if steps:
            out.append({"name": r["name"], "path": r["path"], "steps": steps})
    return out


def parse_strengths(text: str) -> list[float]:
    """"0.5, 0.75, 1" -> [0.5, 0.75, 1.0]; a ValueError with a sentence when a value is not a strength."""
    parts = [p.strip() for p in str(text or "").replace(";", ",").split(",") if p.strip()]
    if not parts:
        raise ValueError("Give at least one strength, like 1 or 0.5, 0.75, 1.")
    values = []
    for p in parts:
        try:
            v = float(p)
        except ValueError:
            raise ValueError(f"{p!r} is not a number.") from None
        if not 0 < v <= tryit.MAX_STRENGTH:
            raise ValueError(f"A strength must be above 0 and at most {tryit.MAX_STRENGTH:g} (the base model is its "
                             "own switch).")
        if v not in values:
            values.append(v)
    if len(values) > tryit.MAX_STRENGTHS:
        raise ValueError(f"At most {tryit.MAX_STRENGTHS} strengths at a time.")
    return values


def run_defaults(run_dir: str | Path) -> dict[str, Any]:
    """The render settings and first prompt a run suggests: its samples section (seconds, steps, guidance, seed) and
    the first training song's caption and lyrics (comfy_workflow's pick), plus whether it has lyrics at all."""
    from ..comfy_workflow import _first_prompt

    out: dict[str, Any] = {"seconds": 30.0, "steps": 50, "guidance": 7.0, "seed": 42, "caption": "", "lyrics": "",
                           "family": "acestep15", "lyrics_supported": True}
    try:
        cfg = tryit.run_config(Path(run_dir))
    except Exception:  # noqa: BLE001
        return out
    samples = cfg.samples or {}
    for key in ("seconds", "steps", "guidance", "seed"):
        if samples.get(key) is not None:
            out[key] = samples[key]
    prompt = _first_prompt(cfg)
    out.update(caption=prompt["caption"], lyrics=prompt["lyrics"], family=cfg.family,
               lyrics_supported=cfg.family == "acestep15")
    return out


def past_jobs(run_dir: str | Path) -> list[dict]:
    """The run's Try it jobs, newest first: [{"path", "name", "status"}]."""
    folder = Path(run_dir) / "tryit"
    jobs = []
    for d in sorted(folder.iterdir(), reverse=True) if folder.is_dir() else []:
        status = read_status(d) if d.is_dir() else None
        if status is not None:
            jobs.append({"path": str(d), "name": d.name, "status": status})
    return jobs[:JOBS_SHOWN]


def workflow_at(run_dir: str | Path, strength: float) -> Path:
    """Write a ComfyUI workflow for the run's exported LoRA at `strength`: `<lora>.s<strength>.workflow.json`."""
    from ..comfy_workflow import workflow_for
    from ..prep.store import atomic_write

    run_dir = Path(run_dir)
    cfg = tryit.run_config(run_dir)
    status = read_status(run_dir) or {}
    rel = (status.get("exports") or {}).get("lora")
    lora = run_dir / str(rel) if rel else run_dir / f"{cfg.name}.safetensors"
    if not lora.is_file():
        raise FileNotFoundError("the run has no exported LoRA yet (it is written when the run ends)")
    graph = workflow_for(cfg, lora, strength=strength)
    if graph is None:
        raise ValueError("this model family has no ComfyUI workflow")
    path = lora.with_name(f"{lora.stem}.s{strength:g}.workflow.json")
    atomic_write(path, json.dumps(graph, indent=1, ensure_ascii=False).encode("utf-8"))
    return path


# ----------------------------------------------------------------------------------------------------------------
# The page
# ----------------------------------------------------------------------------------------------------------------

def build() -> None:
    st = state.get()
    view: dict[str, Any] = {"runs": [], "job": None, "painted": None, "rows": []}
    with frame("tryit"):
        page_title("Try it", "Render your own prompts with a checkpoint of a run, at one or several strengths, next to "
                             "the base model. Runs on this PC's GPU, one job at a time with training.")

        with card("LoRA", "music_note"):
            with ui.row().classes("w-full items-start gap-3 no-wrap"):
                run_sel = ui.select({}, label="Run").props("outlined dense").classes("flex-1").mark("tryit-run")
                step_sel = ui.select({}, label="Checkpoint (step)").props("outlined dense").classes("w-56") \
                    .mark("tryit-step")
            run_info = ui.label("").classes("rz-hint")

        with card("Prompts", "edit_note", "Up to four prompts. Each renders once per strength, with the same seed, so "
                                          "the songs differ only by the LoRA."):
            prompt_box = ui.column().classes("w-full gap-3")
            with ui.row().classes("gap-2"):
                add_btn = button("Add a prompt", icon="add")
                fill_btn = button("Use the first training song", icon="library_music")

        with card("Render", "tune"):
            with ui.row().classes("w-full no-wrap gap-3"):
                seconds = ui.number("Seconds", value=30, min=1, max=380).props("outlined dense").classes("w-full")
                seed = ui.number("Seed", value=42, min=0, precision=0).props("outlined dense").classes("w-full")
                steps = ui.number("Sampler steps", value=50, min=1, max=200, precision=0).props("outlined dense") \
                    .classes("w-full")
                guidance = ui.number("Guidance", value=7.0, min=0, max=30).props("outlined dense").classes("w-full")
            with ui.row().classes("w-full items-center no-wrap gap-3"):
                strengths = ui.input("Strengths", value="1").props("outlined dense").classes("flex-1") \
                    .mark("tryit-strengths")
                button("Strength sweep", icon="tune", on_click=lambda: strengths.set_value(SWEEP)).mark("tryit-sweep")
                base_sw = ui.switch("Also without the LoRA (base model)", value=True)
            ui.label("Strength is ComfyUI's LoRA strength: 1 is how the LoRA trained, lower blends toward the base "
                     "model. A sweep shows which strength to set in ComfyUI.").classes("rz-hint")
            with ui.row().classes("items-center gap-3"):
                go_btn = button("Render", icon="play_arrow", kind="primary").mark("tryit-render")
                stop_btn = button("Stop", icon="stop")
                stop_btn.set_visibility(False)
                badge = StatusBadge("none")
                job_state = ui.label("").classes("text-sm rz-num rulz-muted")

        with card("Results", "library_music"):
            jobs_sel = ui.select({}, label="Renders of this run").props("outlined dense").classes("w-96") \
                .mark("tryit-jobs")
            results = ui.column().classes("w-full gap-3")

        # ------------------------------------------------------------------------------------------------------
        def prompt_row(caption: str = "", lyrics: str = "") -> None:
            if len(view["rows"]) >= MAX_PROMPT_ROWS:
                notify_error(f"At most {MAX_PROMPT_ROWS} prompts.")
                return
            row: dict = {}
            with prompt_box:
                with ui.row().classes("w-full items-start no-wrap gap-3") as el:
                    row["caption"] = ui.textarea("Caption", value=caption).props("outlined dense autogrow") \
                        .classes("flex-1")
                    row["lyrics"] = ui.textarea("Lyrics", value=lyrics).props("outlined dense autogrow") \
                        .classes("flex-1")
                    row["lyrics"].set_visibility(view.get("lyrics_supported", True))

                    def remove(r=row, e=el) -> None:
                        view["rows"].remove(r)
                        prompt_box.remove(e)

                    button("", icon="close", on_click=remove).props("dense flat")
            view["rows"].append(row)

        add_btn.on_click(lambda: prompt_row())

        async def fill_first() -> None:
            if not run_sel.value:
                return
            d = await run.io_bound(run_defaults, run_sel.value)
            if view["rows"]:
                view["rows"][0]["caption"].set_value(d["caption"])
                view["rows"][0]["lyrics"].set_value(d["lyrics"])
            else:
                prompt_row(d["caption"], d["lyrics"])

        fill_btn.on_click(fill_first)

        async def load_runs() -> None:
            view["runs"] = await run.io_bound(try_runs, st.output_root())
            run_sel.set_options({r["path"]: r["name"] for r in view["runs"]})
            if view["runs"] and run_sel.value not in {r["path"] for r in view["runs"]}:
                run_sel.set_value(view["runs"][0]["path"])
            elif not view["runs"]:
                run_info.set_text("No run on this computer has a checkpoint yet. Train one, or download a vast.ai "
                                  "run's checkpoints on the Fleet tab.")

        async def on_run() -> None:
            path = run_sel.value
            info = next((r for r in view["runs"] if r["path"] == path), None)
            if info is None:
                return
            audio.ROOTS.add(path)
            step_sel.set_options({s: str(s) for s in reversed(info["steps"])})
            step_sel.set_value(info["steps"][-1])
            d = await run.io_bound(run_defaults, path)
            view["lyrics_supported"] = d["lyrics_supported"]
            seconds.set_value(d["seconds"])
            seed.set_value(d["seed"])
            steps.set_value(d["steps"])
            guidance.set_value(d["guidance"])
            for r in view["rows"]:
                r["lyrics"].set_visibility(d["lyrics_supported"])
            if not view["rows"]:
                prompt_row(d["caption"], d["lyrics"])
            run_info.set_text(f"{len(info['steps'])} checkpoint{'s' if len(info['steps']) != 1 else ''}. A run with "
                              "a weight average renders the average.")
            await load_jobs()

        run_sel.on_value_change(on_run)

        async def load_jobs(select: str | None = None) -> None:
            path = run_sel.value
            jobs = await run.io_bound(past_jobs, path) if path else []
            jobs_sel.set_options({j["path"]: f"{j['name']} ({j['status'].get('state', '')})" for j in jobs})
            if select:
                jobs_sel.set_value(select)
            elif jobs and jobs_sel.value not in {j["path"] for j in jobs}:
                jobs_sel.set_value(jobs[0]["path"])
            elif not jobs:
                results.clear()
                view["painted"] = None

        async def paint(job: str | None) -> None:
            """The renders of a job as a grid: one row per prompt, one player per strength."""
            if not job:
                return
            status = await run.io_bound(read_status, job) or {}
            renders = [r for r in status.get("renders") or [] if isinstance(r, dict)]
            key = (job, len(renders), status.get("state"))
            if key == view["painted"]:
                return
            view["painted"] = key
            results.clear()
            run_dir = str(Path(job).parent.parent)
            audio.ROOTS.add(run_dir)
            labels: list[str] = []
            strengths_of: dict[str, float | None] = {}
            for r in renders:
                if r["label"] not in labels:
                    labels.append(r["label"])
                    strengths_of[r["label"]] = r.get("strength")
            names = list(dict.fromkeys(r["name"] for r in renders))
            with results:
                if status.get("error"):
                    ui.label(status["error"]).classes("rz-err text-sm")
                if status.get("step"):
                    ui.label(f"Checkpoint {status['step']}" + (" (weight average)" if status.get("ema") else "")) \
                        .classes("text-sm rulz-muted")
                for name in names:
                    ui.label(name).classes("text-sm rulz-mono")
                    with ui.row().classes("w-full gap-3 no-wrap items-start"):
                        for label in labels:
                            r = next((x for x in renders if x["name"] == name and x["label"] == label), None)
                            with ui.column().classes("flex-1 gap-1 min-w-0").mark(f"tryit-{name}-{label}"):
                                s = strengths_of[label]
                                ui.label("Base model" if s is None else f"Strength {s:g}").classes("text-sm")
                                if r is not None:
                                    await audio_player(run_dir, Path(job) / r["path"])
                with ui.row().classes("gap-2 items-center"):
                    for label in labels:
                        s = strengths_of[label]
                        if s is not None:
                            button(f"ComfyUI workflow at {s:g}", icon="download",
                                   on_click=lambda v=s: save_workflow(run_dir, v)).props("dense")

        async def save_workflow(run_dir: str, value: float) -> None:
            try:
                path = await run.io_bound(workflow_at, run_dir, value)
            except Exception as e:  # noqa: BLE001
                notify_error(e)
                return
            notify_ok(f"Saved {path.name} next to the LoRA.")

        jobs_sel.on_value_change(lambda e: paint(e.value))

        async def start() -> None:
            path = run_sel.value
            if not path:
                notify_error("Choose a run first.")
                return
            try:
                values = parse_strengths(strengths.value)
            except ValueError as e:
                notify_error(e)
                return
            prompts = [{"name": f"prompt{i + 1}", "caption": r["caption"].value or "",
                        "lyrics": (r["lyrics"].value or "") if view.get("lyrics_supported", True) else ""}
                       for i, r in enumerate(view["rows"])]
            request = {"run": path, "step": int(step_sel.value) if step_sel.value else None, "prompts": prompts,
                       "strengths": values, "base": bool(base_sw.value), "seconds": seconds.value,
                       "seed": int(seed.value or 0), "steps": int(steps.value or 50), "guidance": guidance.value,
                       "hf_cache_dir": st.settings.hf_cache_dir}
            try:
                tryit.check_request(request)
                job = tryit_job_dir(path, time.strftime("%Y%m%d-%H%M%S", time.gmtime()))
                await run.io_bound(st.tryit.start, job, request)
            except (ValueError, JobError, OSError) as e:
                notify_error(e)
                return
            view["job"] = str(job)  # shown as soon as it has a status (tick)

        go_btn.on_click(start)

        def stop() -> None:
            job = st.tryit.current_job_dir()
            if job is not None and st.tryit.is_running():
                (Path(job) / tryit.STOP_FILE).write_text("stop", encoding="utf-8")
                notify_ok("Stopping after the song that is rendering.")

        stop_btn.on_click(stop)

        async def tick() -> None:
            running = st.tryit.is_running()
            stop_btn.set_visibility(running)
            go_btn.set_enabled(not running)
            job = st.tryit.current_job_dir()
            status = await run.io_bound(read_status, job) if job else None
            if status:
                state_name = str(status.get("state") or "")
                if state_name in ("loading", "rendering") and not running:
                    state_name = "interrupted"
                badge.set(state_name if state_name in ("done", "failed", "stopped", "interrupted") else
                          ("starting" if state_name == "loading" else "sampling"))
                job_state.set_text(f"{status.get('done', 0)} of {status.get('total', 0)} songs" +
                                   (" (loading the model)" if state_name == "loading" else ""))
                if view.get("job") == str(job) and str(job) not in (jobs_sel.options or {}) \
                        and str(Path(job).parent.parent) == str(run_sel.value):
                    await load_jobs(select=str(job))  # the job just started: show it
                if jobs_sel.value == str(job):
                    await paint(str(job))
            else:
                badge.set("none")
                job_state.set_text("")

        ui.timer(1.0, tick)
        ui.timer(0.1, load_runs, once=True)
