"""Try it: render your own prompts with one of a run's checkpoints or with one or two LoRA files, at one or several
strengths (a strength sweep), next to the base model, and save a ComfyUI workflow at the strength you liked. The renders
run as a GPU job (rulzmusic.tryit) and stay in `<run>/tryit/<time>/`, those of LoRA files in
`<output folder>/_lora_files/tryit/<time>/`."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

from nicegui import run, ui

from .. import lorafile, publish, tryit
from . import audio, state
from .compare_page import base_model_refusal, run_export, running_run_dir
from .frame import StatusBadge, ask, frame, notify_error, notify_ok
from .jobs import LORA_FILES_DIR, JobError, list_runs, read_status, safe_relative, tryit_job_dir
from .license_dialog import ensure_sa3_license
from .monitor_page import is_remote_running
from .player import audio_player
from .runconfig import recommend
from .theme import button, named
from .widgets import card, page_title

SWEEP = "0.5, 0.75, 1, 1.25"
MAX_PROMPT_ROWS = 4
JOBS_SHOWN = 8
WORKFLOW_FAMILIES = ("acestep15", "stableaudio3")  # the families comfy_workflow has a graph for
EXPORT_NAME_MAX = 120  # export_checkpoint's limit (that module loads torch, so it is not imported here)
_EXPORT_LOCK = threading.Lock()  # two workflow buttons of one checkpoint must not export it twice at once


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


def lora_choices(output_root: str | Path) -> dict[str, str]:
    """{path: "run / file"} of the LoRAs in this computer's runs that Try it can load, newest run first."""
    out = {}
    for r in publish_runs(output_root):
        for name in r["loras"]:
            path = Path(r["path"]) / name
            try:
                lorafile.inspect(path)
            except lorafile.LoraFileError:
                continue
            out[str(path)] = f"{r['name']} / {name}"
    return out


def files_request(paths: list[str], second: Any, output_root: str | Path, gpu_gb: float | None) -> dict[str, Any]:
    """The part of a Try it request that says which LoRA files to load (a LoraFileError or ValueError when they cannot
    be): the first is swept, the second stays at strength `second`. The base model is in int8 where the wizard would
    train it so. When the first file lies in a run of this app (its PEFT folder included), the base model comes from the
    run's own model folders, and is in int8 when the run trained on that."""
    files = [lorafile.inspect(p) for p in paths]
    lorafile.check_pair(files)
    first = files[0]
    out: dict[str, Any] = {"family": first.family, "loras": [{"path": str(f.path)} for f in files]}
    for x in out["loras"][1:]:
        if second is None or not 0 < second <= tryit.MAX_STRENGTH:
            raise ValueError(f"Give the second LoRA file a strength above 0 and at most {tryit.MAX_STRENGTH:g}.")
        x["strength"] = second
    if first.family == "acestep15":
        out["base_precision"] = recommend(gpu_gb, 0, first.variant)["base_precision"]
    root = Path(output_root).absolute()
    run = next((p for p in list(first.path.parents)[:2] if p.parent == root), None)
    if run is not None:
        try:
            cfg = tryit.run_config(run)
        except Exception:  # noqa: BLE001  (not a run folder, or a damaged one: the downloaded model is used)
            return out
        if cfg.family == first.family and (cfg.model or {}).get("variant") == first.variant:
            out["model_dirs"] = {k: str(cfg.model[k]) for k in tryit.MODEL_DIR_KEYS if cfg.model.get(k)}
            if first.family == "acestep15" and cfg.model.get("base_precision") == "int8":
                out["base_precision"] = "int8"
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
               lyrics_supported=cfg.family != "stableaudio3")  # the others sing
    return out


def past_jobs(run_dir: str | Path) -> list[dict]:
    """The run's Try it jobs, newest first: [{"path", "name", "status"}]."""
    folder = Path(run_dir) / "tryit"
    jobs = []
    for d in sorted(folder.iterdir(), reverse=True) if folder.is_dir() else []:
        status = read_status(d) if d.is_dir() else None
        if status is not None:
            jobs.append({"path": str(d), "name": d.name, "status": status})
            if len(jobs) == JOBS_SHOWN:
                break
    return jobs


def lora_header(path: str | Path) -> dict[str, str]:
    """The metadata of a .safetensors file ({} when it cannot be read), without loading torch. `rulzmusic_<name>`
    entries also come as `<name>`."""
    try:
        with open(path, "rb") as f:
            size = int.from_bytes(f.read(8), "little")
            if not 0 < size <= 100 * 1024 * 1024:
                return {}
            meta = json.loads(f.read(size)).get("__metadata__")
    except (OSError, ValueError, AttributeError):
        return {}
    if not isinstance(meta, dict):
        return {}
    return {**{k[len("rulzmusic_"):]: v for k, v in meta.items() if k.startswith("rulzmusic_")}, **meta}


def final_export(run_dir: Path, step: int) -> Path | None:
    """The run's own exported LoRA when it is the one of `step`, else None."""
    rel = ((read_status(run_dir) or {}).get("exports") or {}).get("lora")
    if not rel or not isinstance(rel, str) or not safe_relative(rel):
        return None
    lora = run_dir / rel
    return lora if lora.is_file() and publish.lora_step(lora_header(lora)) == step else None


def step_export(run_dir: Path, run_name: str, step: int) -> tuple[str, Path | None]:
    """Where the export of checkpoint `step` goes: (name, None) when it has to be made, (name, LoRA) when an earlier
    one of this checkpoint is there. A name whose files are something else's is left alone."""
    checkpoint = run_dir / "checkpoints" / f"checkpoint-{step:06d}"
    weights = [p for p in (checkpoint / "ema.safetensors", checkpoint / "trainable.safetensors") if p.is_file()]
    made = weights[0].stat().st_mtime if weights else 0.0
    for i in range(1, 100):
        tail = f"-step{step:06d}" + ("" if i == 1 else f"-{i}")
        name = run_name[:EXPORT_NAME_MAX - len(tail)] + tail
        lora = run_dir / f"{name}.safetensors"
        if lora.is_file():
            if lora_header(lora).get("chosen_step") != str(step):
                continue
            # older than the checkpoint: the run was trained again since, so it is exported again
            return name, lora if lora.stat().st_mtime >= made else None
        parts = ("_peft", "_sa3.safetensors", ".NOTICE.txt", ".LICENSE.md", ".workflow.json")
        if not any((run_dir / f"{name}{part}").exists() for part in parts):
            return name, None
    raise FileExistsError(f"no free file name for checkpoint {step} in {run_dir}")


def lora_of_step(run_dir: Path, run_name: str, step: int, hf_cache_dir: str = "") -> Path:
    """The LoRA file of checkpoint `step`: the run's own export when that is this step, else the checkpoint exported to
    `<run>-step<step>` (in a subprocess). Refused as Keep this one refuses."""
    lora = final_export(run_dir, step)
    if lora is not None:
        return lora
    with _EXPORT_LOCK:
        name, lora = step_export(run_dir, run_name, step)
        if lora is not None:
            return lora
        if not (run_dir / "checkpoints" / f"checkpoint-{step:06d}" / "state.json").is_file():
            raise FileNotFoundError("The checkpoint for this step is not on this PC: download the checkpoints first.")
        refusal = base_model_refusal(run_dir, hf_cache_dir)
        if refusal:
            raise ValueError(refusal)
        return Path(run_export(run_dir.resolve(), step, name)["lora"])


def workflow_at(job_dir: str | Path, strength: float, prompt: str | None = None, *, running: Path | None = None,
                hf_cache_dir: str = "") -> tuple[Path, Path]:
    """Write a ComfyUI workflow for what a Try it job rendered: its checkpoint at `strength`, with the prompt named
    `prompt` (None: the first), seed, seconds, sampler steps and guidance of the job's request. `running` is the run
    folder training on this PC now. Returns (the workflow, its LoRA). Blocking: call it from a worker thread."""
    from ..comfy_workflow import workflow_for
    from ..prep.store import atomic_write

    job_dir = Path(job_dir)
    run_dir = job_dir.parent.parent
    if (running is not None and Path(running).resolve() == run_dir.resolve()) or is_remote_running(run_dir):
        raise ValueError("This run is still training: wait for it to finish, or stop it first.")
    cfg = tryit.run_config(run_dir)
    if cfg.family not in WORKFLOW_FAMILIES:
        raise ValueError("this model family has no ComfyUI workflow")
    step = (read_status(job_dir) or {}).get("step")
    if not isinstance(step, int):
        raise ValueError("this render does not say which checkpoint it used")
    request = tryit.check_request(json.loads((job_dir / tryit.REQUEST_FILE).read_text(encoding="utf-8")))
    said = next((p for p in request["prompts"] if prompt in (None, p["name"])), None)
    if said is None:
        raise ValueError(f"the render has no prompt named {prompt!r}")
    lora = lora_of_step(run_dir, cfg.name, step, hf_cache_dir)
    note = (f"Made from a Try it render of checkpoint {step}: its prompt ({said['name']}), strength, seed, length, "
            "sampler steps and guidance. ComfyUI runs its own sampler, so the song will be close, not identical.")
    if cfg.family == "acestep15":
        note += (" The render had no BPM, key or time signature, and this node needs them: they are the first training "
                 "song's (else 120, C major, 4). Change them as you like.")
    graph = workflow_for(cfg, lora, strength=strength, seconds=request["seconds"], seed=request["seed"],
                         caption=said["caption"], lyrics=said["lyrics"], steps=request["steps"],
                         guidance=request["guidance"], note=note)
    path = lora.with_name(f"{lora.stem}.{said['name']}.s{strength:g}.workflow.json")
    atomic_write(path, json.dumps(graph, indent=1, ensure_ascii=False).encode("utf-8"))
    return path, lora


# ----------------------------------------------------------------------------------------------------------------
# The page
# ----------------------------------------------------------------------------------------------------------------

def publish_runs(output_root: str | Path) -> list[dict]:
    """Runs of this computer with a LoRA to publish: [{"name", "path", "loras"}], newest first."""
    out = []
    for r in list_runs(output_root):
        loras = publish.lora_files(r["path"])
        if loras:
            out.append({"name": r["name"], "path": r["path"], "loras": loras})
    return out


def publish_preview(run_dir: str | Path, lora: str, repo: str, samples: bool, rights_note: bool) -> dict:
    """What Publish would upload: {"files", "card"}; a PublishError says why it cannot."""
    import tempfile

    with tempfile.TemporaryDirectory(prefix="rulz-preview-") as tmp:
        files = publish.stage(run_dir, lora, repo, tmp, samples, rights_note)
        return {"files": files, "card": (Path(tmp) / "README.md").read_text(encoding="utf-8")}


def build() -> None:
    st = state.get()
    view: dict[str, Any] = {"runs": [], "job": None, "painted": None, "grid": None, "rows": []}
    with frame("tryit"):
        page_title("Try it", "Render your own prompts with a checkpoint of a run or a LoRA file, at one or several "
                             "strengths, next to the base model. Runs on this PC's GPU, one job at a time with training.")

        with card("LoRA", "music_note"):
            source = ui.toggle({"run": "A run's checkpoint", "files": "LoRA files"}, value="run").props("no-caps") \
                .mark("tryit-source")
            with ui.row().classes("w-full items-start gap-3 no-wrap") as run_row:
                run_sel = ui.select({}, label="Run").props("outlined dense").classes("flex-1").mark("tryit-run")
                step_sel = ui.select({}, label="Checkpoint (step)").props("outlined dense").classes("w-56") \
                    .mark("tryit-step")
            run_info = ui.label("").classes("rz-hint")
            slots: list[dict[str, Any]] = []
            with ui.column().classes("w-full gap-2") as files_box:
                for i, title in enumerate(("LoRA file", "Second LoRA file (optional)")):
                    with ui.row().classes("w-full items-start gap-3 no-wrap"):
                        slot: dict[str, Any] = {
                            "path": ui.input(title).props('outlined dense clearable stack-label debounce=400 '
                                                          'placeholder="Path of a .safetensors file"')
                            .classes("flex-1").mark(f"tryit-file-{i + 1}"),
                            "pick": ui.select({}, label="From your runs").props("outlined dense").classes("w-80")
                            .mark(f"tryit-pick-{i + 1}")}
                        if i:
                            second = ui.number("Its strength", value=1.0, min=0.05, max=tryit.MAX_STRENGTH, step=0.05) \
                                .props("outlined dense").classes("w-32").mark("tryit-second")
                    slot["info"] = ui.label("").classes("text-sm rulz-muted").mark(f"tryit-info-{i + 1}")
                    slots.append(slot)
                ui.label("LoRAs this app made for ACE-Step 1.5 (LoRA, LoKr) and Stable Audio 3 (LoRA, DoRA), also those "
                         "extracted from a full fine-tune. The strengths below are the first file's; the second keeps its "
                         "own.").classes("rz-hint")
            files_box.set_visibility(False)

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
            jobs_sel = ui.select({}, label="Earlier renders").props("outlined dense").classes("w-96") \
                .mark("tryit-jobs")
            results = ui.column().classes("w-full gap-3")

        with card("Publish to Hugging Face", "cloud_upload",
                  "Uploads a LoRA with its ComfyUI workflow and a model card to a repository of your Hugging Face "
                  "account (signed in with HF_TOKEN or hf auth login). Never the songs, captions or lyrics."):
            with ui.row().classes("w-full items-start gap-3 no-wrap"):
                pub_run = ui.select({}, label="Run").props("outlined dense").classes("flex-1").mark("publish-run")
                pub_lora = ui.select({}, label="LoRA").props("outlined dense").classes("flex-1").mark("publish-lora")
                pub_repo = ui.input("Repository (user/name)").props("outlined dense stack-label").classes("flex-1") \
                    .mark("publish-repo")
            with ui.row().classes("items-center gap-4"):
                pub_private = ui.switch("Private", value=True).mark("publish-private")
                pub_samples = ui.switch("Include the step's sample renders", value=False).mark("publish-samples")
                pub_note = ui.switch("Include my rights note", value=False).mark("publish-note")
            ui.label("Samples rendered from your first song's lyrics sing those lyrics: leave them out unless the "
                     "songs are yours. A run whose rights are unknown is refused.").classes("rz-hint")
            with ui.row().classes("items-center gap-3"):
                preview_btn = button("Preview", icon="visibility").mark("publish-preview")
                pub_btn = button("Publish", icon="cloud_upload").mark("publish-go")
                pub_state = ui.label("").classes("text-sm rulz-muted").mark("publish-state")
            pub_files = ui.label("").classes("rz-hint rz-num").mark("publish-files")
            pub_card = ui.markdown("").classes("w-full").mark("publish-card")

        # ------------------------------------------------------------------------------------------------------
        def with_files() -> bool:
            return source.value == "files"

        def home() -> str | None:
            """The folder whose `tryit` folder holds the renders of what is chosen."""
            return str(Path(st.output_root()) / LORA_FILES_DIR) if with_files() else run_sel.value

        def sings() -> bool:
            return view.get("file_lyrics" if with_files() else "lyrics_supported", True)

        def show_lyrics() -> None:
            for r in view["rows"]:
                r["lyrics"].set_visibility(sings())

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
                    row["lyrics"].set_visibility(sings())

                    def remove(r=row, e=el) -> None:
                        view["rows"].remove(r)
                        prompt_box.remove(e)

                    button("", icon="close", on_click=remove).props('dense flat aria-label="Remove this prompt"') \
                        .tooltip("Remove this prompt")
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
            view["family"] = d["family"]
            seconds.set_value(d["seconds"])
            seed.set_value(d["seed"])
            steps.set_value(d["steps"])
            guidance.set_value(d["guidance"])
            show_lyrics()
            if not view["rows"]:
                prompt_row(d["caption"], d["lyrics"])
            run_info.set_text(f"{len(info['steps'])} checkpoint{'s' if len(info['steps']) != 1 else ''}. A run with "
                              "a weight average renders the average.")
            await load_jobs()

        run_sel.on_value_change(on_run)

        async def on_source() -> None:
            files = with_files()
            for el, shown in ((run_row, not files), (run_info, not files), (fill_btn, not files), (files_box, files)):
                el.set_visibility(shown)
            show_lyrics()
            if files:
                if not view["rows"]:
                    prompt_row()
                choices = await run.io_bound(lora_choices, st.output_root())
                for slot in slots:
                    slot["pick"].set_options(choices)
            await load_jobs()

        source.on_value_change(on_source)

        async def on_file(slot: dict[str, Any]) -> None:
            path = (slot["path"].value or "").strip()
            if path != slot["pick"].value:
                slot["pick"].set_value(None)
            text, bad = "", False
            if path:
                try:
                    file = await run.io_bound(lorafile.inspect, path)
                except lorafile.LoraFileError as e:
                    text, bad = str(e), True
                else:
                    text = f"{file.name}: {file.label()}"
                if path != (slot["path"].value or "").strip():  # changed while the file was read
                    return
                if not bad and slot is slots[0]:
                    view["file_lyrics"] = file.family != "stableaudio3"
                    show_lyrics()
            slot["info"].set_text(text)
            slot["info"].classes(add="rz-err" if bad else "rulz-muted", remove="rulz-muted" if bad else "rz-err")

        for slot in slots:
            slot["path"].on_value_change(lambda _, s=slot: on_file(s))
            slot["pick"].on_value_change(lambda e, s=slot: s["path"].set_value(e.value) if e.value else None)

        async def load_jobs(select: str | None = None) -> None:
            path = home()
            jobs = await run.io_bound(past_jobs, path) if path else []
            if path != home():  # something else was chosen while reading
                return
            jobs_sel.set_options({j["path"]: f"{j['name']} ({j['status'].get('state', '')})" for j in jobs})
            if select:
                jobs_sel.set_value(select)
            elif jobs and jobs_sel.value not in {j["path"] for j in jobs}:
                jobs_sel.set_value(jobs[0]["path"])
            elif not jobs:
                results.clear()
                view["painted"] = view["grid"] = None

        def new_grid(job: str, workflows: bool) -> dict[str, Any]:
            """An empty Results card for a job: the lines above the songs, the songs and the workflow buttons. paint
            fills it."""
            results.clear()
            with results:
                lines = {"error": ui.label("").classes("rz-err text-sm"),
                         "loras": ui.label("").classes("text-sm rulz-muted"),
                         "step": ui.label("").classes("text-sm rulz-muted")}
                songs = ui.column().classes("w-full gap-3")
                tools = ui.row().classes("gap-2 items-center flex-wrap")
            for el in (*lines.values(), songs, tools):
                el.set_visibility(False)
            return {"job": job, "workflows": workflows, "renders": [], "lines": lines, "songs": songs, "tools": tools,
                    "strengths": {},  # {label: strength} in the order of the columns
                    "rows": {},       # {prompt name: its row}
                    "cells": {},      # {(prompt name, label): its column}
                    "filled": {},     # {(prompt name, label): its player, or the label that says why there is none}
                    "buttons": []}    # [(prompt name, strength, button)]

        async def paint(job: str | None, status: dict | None = None) -> None:
            """The renders of a job as a grid: one row per prompt, one player per strength. A new song of the job on
            show is added to it; the players that are there stay, so the one you listen to plays on. `status`: the
            job's, when the caller has just read it."""
            if not job:
                return
            if status is None:
                status = await run.io_bound(read_status, job) or {}
            if job != jobs_sel.value:  # another job was chosen while reading
                return
            renders = [r for r in status.get("renders") or [] if isinstance(r, dict)]
            key = (job, renders, status.get("state"))
            if key == view["painted"]:
                return
            view["painted"] = key
            run_dir = str(Path(job).parent.parent)
            audio.ROOTS.add(run_dir)
            workflows = bool(status.get("step")) and (status.get("family") or view.get("family")) in WORKFLOW_FAMILIES
            grid = view["grid"]
            if grid is None or (grid["job"], grid["workflows"]) != (job, workflows) \
                    or renders[:len(grid["renders"])] != grid["renders"]:  # another job, or a song on show has changed
                grid = view["grid"] = new_grid(job, workflows)
            new = renders[len(grid["renders"]):]
            grid["renders"] = renders

            loras = [x for x in status.get("loras") or [] if isinstance(x, dict)]
            for line, text in (
                    ("error", str(status.get("error") or "")),
                    ("loras", " + ".join([str(loras[0].get("name"))] + [f"{x.get('name')} at {x.get('strength')}"
                                                                        for x in loras[1:]]) if loras else ""),
                    ("step", f"Checkpoint {status['step']}" + (" (weight average)" if status.get("ema") else "")
                     if status.get("step") else "")):
                grid["lines"][line].set_text(text)
                grid["lines"][line].set_visibility(bool(text))

            for r in new:
                grid["strengths"].setdefault(r["label"], r.get("strength"))
                if r["name"] not in grid["rows"]:
                    with grid["songs"]:
                        ui.label(r["name"]).classes("text-sm rulz-mono")
                        grid["rows"][r["name"]] = ui.row().classes("w-full gap-3 no-wrap items-start")
            grid["songs"].set_visibility(bool(grid["rows"]))
            for name, row in grid["rows"].items():
                for label, s in grid["strengths"].items():
                    if (name, label) in grid["cells"]:
                        continue
                    with row, ui.column().classes("flex-1 gap-1 min-w-0").mark(f"tryit-{name}-{label}") as cell:
                        ui.label("Base model" if s is None else f"Strength {s:g}").classes("text-sm")
                    grid["cells"][name, label] = cell
            if workflows:
                add_workflow_buttons(grid, new)

            await load_players(grid, run_dir)

        async def load_players(grid: dict[str, Any], run_dir: str) -> None:
            """A player in every cell that has a song and none yet."""
            made = {(r["name"], r["label"]): r for r in reversed(grid["renders"])}  # (two of one place: the first)
            for place, cell in list(grid["cells"].items()):
                rel = made[place].get("path") if place in made else None
                there = grid["filled"].get(place)
                if rel is None or (there is not None and not isinstance(there, ui.label)):
                    continue
                if there is not None:  # a file that could not be read is tried again
                    cell.remove(there)
                shown = None
                grid["filled"][place] = "loading"
                try:
                    with cell:
                        if isinstance(rel, str) and safe_relative(rel):
                            shown = await audio_player(run_dir, Path(grid["job"]) / rel)
                        else:  # checked first: status.json may come from a rented machine
                            shown = ui.label("This render names a file outside the run.").classes("rz-hint")
                finally:
                    grid["filled"][place] = shown
                if view["grid"] is not grid:  # another job was painted while the player loaded
                    return

        def add_workflow_buttons(grid: dict[str, Any], renders: list[dict]) -> None:
            """One button per prompt and strength that was rendered, the prompts in the order of the rows."""
            names = list(grid["rows"])

            def text(name: str, s: float) -> str:  # the prompt is named when there is more than one
                return "ComfyUI workflow" + (f" at {s:g}" if len(names) == 1 else f": {name} at {s:g}")

            for r in renders:
                name, s = r["name"], r.get("strength")
                if s is None:
                    continue
                at = sum(names.index(n) <= names.index(name) for n, _, _ in grid["buttons"])
                with grid["tools"]:
                    btn = button(text(name, s), icon="download").props("dense") \
                        .mark(f"tryit-workflow-{name}-{r['label']}")
                btn.on_click(lambda _=None, b=btn, v=s, n=name: save_workflow(b, grid["job"], v, n))
                if at < len(grid["buttons"]):
                    btn.move(target_index=at)
                grid["buttons"].insert(at, (name, s, btn))
            for name, s, btn in grid["buttons"]:
                btn.set_text(text(name, s))
            grid["tools"].set_visibility(bool(grid["buttons"]))

        async def save_workflow(btn: ui.button, job: str, value: float, name: str) -> None:
            btn.disable()
            btn.props("loading")  # a checkpoint that was not exported yet takes a while
            try:
                path, lora = await run.io_bound(workflow_at, job, value, name, running=running_run_dir(),
                                                hf_cache_dir=st.settings.hf_cache_dir)
            except Exception as e:  # noqa: BLE001
                say, text = notify_error, e
            else:
                say, text = notify_ok, (f"Saved {path.name} next to the LoRA {lora.name}: copy that LoRA into "
                                        "ComfyUI/models/loras.")
            # a repaint (another job) may have deleted the button meanwhile, and its slot with it:
            # the message goes through the results box, which stays
            if results.is_deleted:  # the page is gone
                return
            if not btn.is_deleted:
                btn.props(remove="loading")
                btn.enable()
            with results:
                say(text)

        jobs_sel.on_value_change(lambda e: paint(e.value))

        async def start() -> None:
            path = home()
            files = [(s["path"].value or "").strip() for s in slots]
            if not path or (with_files() and not files[0]):
                notify_error("Choose a LoRA file first." if with_files() else "Choose a run first.")
                return
            try:
                values = parse_strengths(strengths.value)
            except ValueError as e:
                notify_error(e)
                return
            prompts = [{"name": f"prompt{i + 1}", "caption": r["caption"].value or "",
                        "lyrics": (r["lyrics"].value or "") if sings() else ""}
                       for i, r in enumerate(view["rows"])]
            if with_files():
                try:
                    if not st.gpu_loaded:
                        st.gpu = await run.io_bound(state.detect_gpu)
                        st.gpu_loaded = True
                    what = await run.io_bound(files_request, [f for f in files if f], second.value, st.output_root(),
                                              st.gpu["gb"] if st.gpu else None)
                except ValueError as e:
                    notify_error(e)
                    return
                if what.pop("family") == "stableaudio3":
                    if not await ensure_sa3_license(st):
                        return
                    what["license_accepted"] = True
            else:
                what = {"run": path, "step": int(step_sel.value) if step_sel.value else None}
            request = {**what, "prompts": prompts, "strengths": values, "base": bool(base_sw.value), "seconds": seconds.value,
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
                        and str(Path(job).parent.parent) == str(home()):
                    await load_jobs(select=str(job))  # the job just started: show it
                if jobs_sel.value == str(job):
                    await paint(str(job), status)
            else:
                badge.set("none")
                job_state.set_text("")

        # ---- publish
        pub_view: dict[str, Any] = {"runs": []}

        async def load_publish_runs() -> None:
            pub_view["runs"] = await run.io_bound(publish_runs, st.output_root())
            pub_run.set_options({r["path"]: r["name"] for r in pub_view["runs"]})
            if pub_view["runs"] and pub_run.value not in {r["path"] for r in pub_view["runs"]}:
                pub_run.set_value(pub_view["runs"][0]["path"])
            elif not pub_view["runs"]:
                pub_state.set_text("No run on this computer has a LoRA yet.")

        def on_pub_run() -> None:
            info = next((r for r in pub_view["runs"] if r["path"] == pub_run.value), None)
            if info is None:
                return
            pub_lora.set_options(info["loras"])
            pub_lora.set_value(info["loras"][0])
            pub_repo.props(f"placeholder=your-name/{info['name']}")

        pub_run.on_value_change(on_pub_run)

        def pub_args() -> tuple:
            return (pub_run.value, pub_lora.value, (pub_repo.value or "").strip(), bool(pub_samples.value),
                    bool(pub_note.value))

        async def preview() -> dict | None:
            if not pub_run.value or not pub_lora.value:
                notify_error("Choose a run and a LoRA first.")
                return None
            try:
                got = await run.io_bound(publish_preview, *pub_args())
            except publish.PublishError as e:
                pub_state.set_text(str(e))
                notify_error(str(e))
                return None
            pub_files.set_text("Uploads: " + ", ".join(got["files"]))
            pub_card.set_content(got["card"].split("---", 2)[-1])
            pub_state.set_text("")
            return got

        preview_btn.on_click(preview)

        async def do_publish() -> None:
            got = await preview()
            if got is None:
                return
            where = "a private" if pub_private.value else "a PUBLIC"
            with ui.dialog() as dialog, ui.card():
                named(dialog, ui.label("Upload to Hugging Face?").classes("text-lg"))
                ui.label(f"Upload {len(got['files'])} files to {where} repository {pub_args()[2]}? A new repository "
                         "is made " + ("private" if pub_private.value else "public") + "; an existing one keeps its "
                         "visibility.")
                with ui.row().classes("w-full justify-end gap-2"):
                    button("Cancel", on_click=lambda: dialog.submit(False))
                    button("Upload", icon="cloud_upload", kind="primary", on_click=lambda: dialog.submit(True)) \
                        .mark("publish-confirm")
            if not await ask(dialog):
                return
            pub_btn.set_enabled(False)
            pub_state.set_text("Uploading...")
            try:
                run_dir, lora, repo, samples, note = pub_args()
                result = await run.io_bound(publish.publish, run_dir, lora, repo, bool(pub_private.value), samples,
                                            note)
            except Exception as e:  # noqa: BLE001  (no token, no network, no write access: say so)
                pub_state.set_text(f"Not published: {e}")
                notify_error(f"Not published: {e}")
            else:
                pub_state.set_text(f"Published to {result['url']}")
                notify_ok("Published.")
            finally:
                pub_btn.set_enabled(True)

        pub_btn.on_click(do_publish)

        ui.timer(1.0, tick)
        ui.timer(0.1, load_runs, once=True)
        ui.timer(0.1, load_publish_runs, once=True)
