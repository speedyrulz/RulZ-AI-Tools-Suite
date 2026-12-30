"""The local end-to-end run: resolve files, inspect, calibrate, measure, (build + verify)."""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

from . import SCHEMA, calibrate, comfy_env
from .inspect_model import file_sha256, list_layers, quantizable, read_json, write_json
from .workflow import _REMOTE_PREFIXES, tidy_sources


_LOCAL_PATH_KEYS = (("local", "comfy_root"), ("output", "dir"), ("output", "model_dir"))


def _is_windows() -> bool:
    return os.name == "nt"


def check_local_paths(job: dict, windows: bool | None = None) -> None:
    """On Windows, refuse a Linux-style absolute path (``/home/...``) in the job's local folders.

    There ``/home/me/ComfyUI`` silently means ``F:\\home\\me\\ComfyUI`` on the current drive.
    ``//server/share`` (a UNC path) is allowed. ``windows`` defaults to the running platform.
    Missing or non-object sections are left to the code that uses them.
    """
    if windows is None:
        windows = _is_windows()
    if not windows or not isinstance(job, dict):
        return
    for section, key in _LOCAL_PATH_KEYS:
        sec = job.get(section)
        val = sec.get(key) if isinstance(sec, dict) else None
        if isinstance(val, str) and val.startswith("/") and not val.startswith("//"):
            raise ValueError(
                f"{section}.{key} is {val!r}, a Linux path that does not work on Windows. "
                f"Use a Windows path such as C:/ai/ComfyUI.")


def load_job(job_path) -> tuple[dict, Path]:
    job_path = Path(job_path)
    job = read_json(job_path)
    if not isinstance(job, dict) or job.get("kind") != "job":
        raise ValueError(f"{job_path} is not a job.json (kind != 'job')")
    check_local_paths(job)
    return tidy_sources(job), job_path.resolve().parent


TARGETS = ("local", "vast", "instance")  # this PC, a vast.ai rental, a vast.ai instance the user already has


def target_of(job: dict) -> str:
    """``job["target"]`` (``"local"`` when it is not set); ``ValueError`` for one mqo does not know, so that a job meant
    for another machine never runs on this PC instead."""
    target = job.get("target")
    if target is None or target == "":
        return "local"
    if not isinstance(target, str) or target not in TARGETS:
        raise ValueError(f"unknown target {target!r} (use one of {list(TARGETS)})")
    return target


def run_dir_for(job: dict, job_dir) -> Path:
    out = (job.get("output") or {}).get("dir") or f"runs/{job.get('name', 'run')}"
    p = Path(out)
    return p if p.is_absolute() else Path(job_dir) / p


def require_model(job: dict) -> None:
    """``ValueError`` when the job does not say which model to use (only a compare job has none)."""
    model = job.get("model")
    if not isinstance(model, dict) or not isinstance(model.get("source"), str) or not model["source"]:
        raise ValueError("job.model is required: {\"source\": \"local\", a file path, hf:, hf-bucket: or civitai:}")


def recipe_path_for(job: dict, job_dir) -> Path:
    """The file of ``job["recipe"]``, relative to the job file; ``FileNotFoundError`` when it is not there."""
    path = Path(job_dir) / str(job["recipe"])
    if not path.is_file():
        raise FileNotFoundError(f"Recipe file not found: {path}")
    return path


def local_settings(job: dict) -> tuple[Path, object]:
    """``(comfy_root, device)`` from ``job.local`` (device ``"cpu"`` or a CUDA index)."""
    loc = job.get("local") or {}
    root = Path(loc["comfy_root"]) if loc.get("comfy_root") else comfy_env.default_root()
    dev = loc.get("cuda_device")
    return root, ("cpu" if dev is None else dev)


def _absolute_sources(job: dict, job_dir) -> dict:
    """A copy of the job whose relative file-path sources are made absolute against the job file."""
    out = dict(job)

    def fix(src):
        if not isinstance(src, str) or src == "local" or src.startswith(_REMOTE_PREFIXES):
            return src
        p = Path(src).expanduser()
        return str(p if p.is_absolute() else (Path(job_dir) / p).resolve())

    if isinstance(out.get("model"), dict):
        out["model"] = dict(out["model"], source=fix(out["model"].get("source")))
    out["extra_files"] = [dict(ef, source=fix(ef.get("source"))) if "source" in ef else ef
                          for ef in out.get("extra_files", [])]
    return out


def resolve_files(job: dict, models_root: Path, job_dir=None) -> dict:
    """Local paths for the model and extra files via ``mqo.sources`` (imported lazily).

    Relative file paths in sources are taken relative to the job file (``job_dir``). Falls back
    to plain local paths when ``mqo.sources`` is not installed.
    """
    require_model(job)
    if job_dir is not None:
        job = _absolute_sources(job, job_dir)
    try:
        from . import sources  # type: ignore
    except ImportError:
        return _resolve_local_only(job, models_root)
    return sources.resolve_job_files(job, models_root)


def _resolve_local_only(job: dict, models_root: Path) -> dict:
    src = (job.get("model") or {}).get("source", "")
    if src.startswith(("hf:", "hf-bucket:", "civitai:", "http")):
        raise RuntimeError("mqo.sources is not available, so remote model sources cannot be resolved")
    model = Path(src)
    if src == "local" or not model.is_absolute():
        model = Path(models_root) / "diffusion_models" / ((job.get("model") or {}).get("name") or src)
    extra = []
    for ef in job.get("extra_files", []):
        if str(ef.get("source", "local")).startswith(("hf:", "hf-bucket:", "civitai:", "http")):
            raise RuntimeError("mqo.sources is not available, so remote extra files cannot be resolved")
        src_e = ef.get("source", "local")
        p = Path(models_root) / ef["comfy_folder"] / ef["name"] if src_e == "local" else Path(src_e)
        extra.append({"comfy_folder": ef["comfy_folder"], "name": ef["name"], "path": p})
    return {"model": model, "extra_files": extra}


def plan(job: dict, job_dir) -> dict:
    """What a local run would do, without loading any model or downloading anything."""
    job_dir = Path(job_dir)
    root, dev = local_settings(job)
    cal = job.get("calibration") or {}
    prompts, seeds = cal.get("prompts") or ["a photo"], cal.get("seeds") or [1]
    wf_path = job_dir / job.get("workflow", "")
    wf_info = {"path": str(wf_path), "exists": wf_path.is_file()}
    if wf_path.is_file():
        try:
            wf = read_json(wf_path)
            _, info = calibrate.patch_workflow(wf, prompt="x", seed=1, steps=1, model_name="x",
                                               model_node=job.get("model_node"))
            wf_info.update({k: info[k] for k in ("model_node", "text_inputs", "seed_inputs", "steps_inputs")})
        except Exception as e:
            wf_info["error"] = str(e)
    if job.get("compare") is not None:
        from . import compare

        cplan = compare.validate_compare(job)
        info = compare.plan_info(job, cplan, job_dir)
        if info["workflow_error"]:
            wf_info["error"] = info["workflow_error"]
        return {
            "name": job.get("name"), "target": job.get("target", "local"),
            "comfy_root": str(root), "device": dev, "run_dir": str(run_dir_for(job, job_dir)),
            "model_source": cplan["models"][0]["source"],
            "extra_files": [ef.get("name") for ef in job.get("extra_files", [])],
            "workflow": wf_info, "compare": {k: v for k, v in info.items() if k != "steps"},
            "steps": info["steps"],
        }
    require_model(job)
    floor = _floor(job)  # a bad floor setting fails the dry-run too
    from . import sensitivity

    sens = sensitivity.validate_config(job)  # so does a bad measure.sensitivity
    sens_plan = _sensitivity_plan(job, job_dir, sens) if sens else None
    recipe_info = {}
    if job.get("recipe"):
        from . import build

        recipe_info = {"recipe": {"path": str(job_dir / str(job["recipe"]))}}
        try:
            build.load_recipe(recipe_path_for(job, job_dir))
        except (ValueError, OSError) as e:
            recipe_info["recipe"]["error"] = str(e)
    return {
        "name": job.get("name"), "target": job.get("target", "local"),
        "comfy_root": str(root), "device": dev, "run_dir": str(run_dir_for(job, job_dir)),
        "model_source": (job.get("model") or {}).get("source"),
        "extra_files": [ef.get("name") for ef in job.get("extra_files", [])],
        "workflow": wf_info, **recipe_info,
        "sensitivity": (sens_plan["count"] or {"targets": None, "evaluations": None}) if sens_plan else None,
        "steps": [
            "resolve model and extra files",
            "inspect model layers",
            f"calibrate: {max(len(prompts), len(seeds))} runs x {cal.get('steps', 8)} steps, "
            f"<= {cal.get('max_tokens_per_layer', 512)} rows/layer over {cal.get('timestep_samples', 4)} timesteps",
            f"measure: formats {(job.get('measure') or {}).get('formats', ['int8_convrot', 'nvfp4'])}, "
            f"benchmark={(job.get('measure') or {}).get('benchmark', False)}",
        ] + ([sens_plan["text"]] if sens_plan else [])
        + ([f"build {len(job['build'].get('targets') or [])} model(s) from the report"
              + (" and upload them to " + str(job["build"].get("upload")) if job["build"].get("upload") else "")]
             if isinstance(job.get("build"), dict) else [])
        + (["build + verify with job.recipe"] if job.get("recipe") else [])
        + ([f"verify: also build and render an all-{f} reference model" for f in reference_formats(job)]
           if job.get("recipe") and (job.get("verify") or {}).get("enabled") else [])
        + ([f"verify: the original also renders every seed at seed{floor['offset']:+d} (different-seed floor)"]
           if job.get("recipe") and (job.get("verify") or {}).get("enabled") and floor else []),
    }


def _sensitivity_plan(job: dict, job_dir, cfg: dict) -> dict:
    """The dry-run line of the model-output test; it counts the evaluations when the model is a local file."""
    from . import sensitivity

    text = (f"model-output test (in calibrate): {cfg['granularity']} targets, formats {cfg['formats']}, "
            f"{cfg['steps']} sampled step(s) x {cfg['runs']} run(s), one extra model evaluation each")
    out = {"text": text, "count": None}
    src = (job.get("model") or {}).get("source") or ""
    path = None if (not src or src == "local" or src.startswith(_REMOTE_PREFIXES)) else _local_input(src, job_dir)
    if path is not None and path.is_file():
        try:
            count = sensitivity.plan_count(job, quantizable(list_layers(path)))
        except Exception:  # the dry-run never fails on a header it cannot read
            count = None
        if count:
            out["count"] = count
            out["text"] = text + f": {count['targets']} targets, {count['evaluations']} evaluations"
    return out


def _floor(job: dict):
    """``verify.validate_floor(job)``: ``{"offset"}`` or ``None``; ``ValueError`` for a bad setting."""
    from . import verify

    return verify.validate_floor(job)


def prepare(job: dict, job_dir, *, init_nodes: bool, files_resolver=None) -> tuple[dict, Path]:
    """Resolve files and set ComfyUI up; returns ``(files, run_dir)``.

    ``files_resolver(job, models_root, job_dir)`` replaces :func:`resolve_files` (compare jobs).
    """
    reference_formats(job)  # a bad verify.references fails before anything loads
    _floor(job)  # so does a bad verify.seed_floor / floor_seed_offset
    from . import sensitivity

    sensitivity.validate_config(job)  # and a bad measure.sensitivity, before any download
    specs = []
    if job.get("build") is not None:
        from . import upload

        upload.validate_build(job)  # so does a bad build block
    if job.get("input_files") is not None:
        from . import sources

        specs = sources.input_file_specs(job)
    for source, name in specs:  # missing local input files fail before any model is fetched
        if not source.startswith(_REMOTE_PREFIXES) and not _local_input(source, job_dir).is_file():
            raise FileNotFoundError("Input file not found: " + name)
    root, dev = local_settings(job)
    out_dir = run_dir_for(job, job_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = [job.get("model"), *(job.get("extra_files") or []), *((job.get("compare") or {}).get("models") or [])]
    wanted = [item.get("source") for item in wanted if isinstance(item, dict)] + [source for source, _ in specs]
    if any(isinstance(source, str) and source.startswith(_REMOTE_PREFIXES) for source in wanted):
        print("[mqo] step: downloading model files", flush=True)  # the ones that are here already are not fetched again
    input_dir = stage_input_files(specs, job_dir, out_dir)
    files = (files_resolver or resolve_files)(job, root / "models", job_dir)
    comfy_env.setup(root, dev, init_nodes=init_nodes,
                    load_custom_nodes=bool((job.get("local") or {}).get("load_custom_nodes", False)))
    if input_dir is not None:  # LoadImage looks here; the user's ComfyUI/input is never touched
        import folder_paths

        folder_paths.set_input_directory(str(input_dir))
    return files, out_dir


def _local_input(source: str, job_dir) -> Path:
    p = Path(source).expanduser()
    return p if p.is_absolute() else Path(job_dir) / p


def stage_input_files(specs, job_dir, out_dir):
    """Put the job's ``input_files`` into ``<run dir>/comfy_input``; returns that folder, or ``None``."""
    if not specs:
        return None
    from . import sources

    dest = Path(out_dir) / "comfy_input"
    dest.mkdir(parents=True, exist_ok=True)
    for source, name in specs:
        if source.startswith(_REMOTE_PREFIXES):
            (dest / name).unlink(missing_ok=True)  # our own copy from an earlier run
            sources.resolve_source(source, dest, name)
        else:
            shutil.copyfile(_local_input(source, job_dir), dest / name)
    return dest


def _build_dir(job: dict, job_dir, out_dir) -> Path:
    d = (job.get("output") or {}).get("build_dir")
    if not d:
        return Path(out_dir) / "build"
    p = Path(d)
    return p if p.is_absolute() else Path(job_dir) / p


def prepare_builds(job: dict, job_dir, files, out_dir):
    """Plan ``job["build"]`` and run every check that can fail early, before the calibration.

    Returns ``None`` without a build block. Raises when the bucket cannot be written to, when a
    name already exists there, or when a local file would be overwritten.
    """
    from . import upload

    plan = upload.validate_build(job)
    if plan is None:
        return None
    stem = Path(files["model"]).stem
    build_dir = _build_dir(job, job_dir, out_dir)
    items = [{"target": t, "name": upload.output_name(stem, t)} for t in plan["targets"]]
    for it in items:
        it["path"] = build_dir / it["name"]
        if it["path"].resolve() == Path(files["model"]).resolve():
            raise ValueError(f"{it['name']} would overwrite the source model")
        if it["path"].exists() and not _written_by_mqo(it["path"]):
            raise ValueError(f"{it['path']} exists and was not written by mqo; move it away")
    uploader = None
    if plan["upload"]:
        uploader = upload.open_uploader(plan["upload"])
        uploader.probe()
        for it in items:
            uploader.refuse_existing(it["name"])
    return {"plan": plan, "items": items, "uploader": uploader, "build_dir": build_dir}


def _uploads_doc(state, entries):
    plan = state["plan"]["upload"]
    return {"schema": SCHEMA, "kind": "uploads",
            "bucket": plan["bucket"] if plan else None, "prefix": plan["prefix"] if plan else None,
            "files": entries}


def run_builds(state, files, out_dir, report_path) -> list[dict]:
    """Build every target from the measured report, upload it, and write ``uploads.json``.

    One failing target never loses the others; the failures are raised at the end.
    """
    from . import build
    from .upload import GB

    out_dir = Path(out_dir)
    report = read_json(report_path)
    report_sha = file_sha256(report_path)
    sha_cache = out_dir / "model.sha256.json"
    model_sha = file_sha256(files["model"], sha_cache)
    insp = None
    entries, failed = [], []
    finished = {}  # files of this run that later targets can take layers from
    uploader = state["uploader"]
    for it in state["items"]:
        target, name, path = it["target"], it["name"], it["path"]
        entry = {"name": name, "remote_path": None, "bytes": None, "sha256": None, "recipe": None,
                 "estimate": None, "status": "failed"}
        entries.append(entry)
        try:
            if target["kind"] == "all":
                insp = insp or list_layers(files["model"])
                recipe = reference_recipe(target["format"], insp, files["model"], model_sha)
            else:
                from . import optimize

                recipe = optimize.make_recipe(report, target_bytes=round(target["target_gb"] * GB),
                                              speed_weight=target["speed_weight"], output_name=name,
                                              report_sha256=report_sha,
                                              metric=target.get("metric", "auto"),
                                              allow_synthetic_nvfp4=target.get("allow_synthetic_nvfp4", False))
            recipe_file = out_dir / "recipes" / (Path(name).stem + ".json")
            write_json(recipe_file, recipe)
            entry["recipe"] = f"recipes/{recipe_file.name}"
            entry["estimate"] = recipe.get("estimate")
            if target["kind"] == "vram_target" and entry["estimate"]:
                if entry["estimate"].get("bytes", 0) > target["target_gb"] * GB:
                    entry["target_missed"] = True
                    print(f"[mqo] {name}: the mix cannot reach {target['target_gb']} GB", flush=True)
            up_to_date = _up_to_date(path, recipe, model_sha)
            if not up_to_date:
                summary = build.build_model(recipe, files["model"], path, sha_cache=sha_cache, reuse=finished)
                print(f"[mqo] wrote {summary['out']} ({summary['bytes']} bytes)", flush=True)
            finished[path] = _reusable_formats(up_to_date)
            entry.update(bytes=path.stat().st_size, sha256=file_sha256(path), status="built")
            if uploader is not None:
                entry["remote_path"] = uploader.upload(path, name)  # re-checks the name; verifies the size
                entry["status"] = "uploaded"
                path.unlink()  # only after the remote size matched
                del finished[path]
                print(f"[mqo] uploaded {entry['remote_path']}", flush=True)
        except Exception as exc:
            entry["status"] = "failed"
            entry["error"] = f"{type(exc).__name__}: {exc}"
            failed.append(name)
            print(f"[mqo] {name} failed: {entry['error']}", flush=True)
        write_json(out_dir / "uploads.json", _uploads_doc(state, entries))
    write_json(out_dir / "uploads.json", _uploads_doc(state, entries))
    if failed:
        raise RuntimeError(f"{len(failed)} of {len(entries)} builds failed: {', '.join(failed)} (see uploads.json)")
    return entries


def run_local(job: dict, job_dir) -> Path:
    """Calibrate and measure (and build + verify when ``job["recipe"]`` names a recipe file).

    Returns the run folder holding ``report.json`` (and ``verify.json``).
    """
    if job.get("compare") is not None:
        from . import compare

        return compare.run_compare(job, job_dir)
    t0 = time.time()
    job_dir = Path(job_dir)
    if job.get("recipe"):  # a missing or unreadable recipe fails before any download
        from . import build

        build.load_recipe(recipe_path_for(job, job_dir))
    files, out_dir = prepare(job, job_dir, init_nodes=True)
    write_json(out_dir / "job.used.json", job)
    builds = prepare_builds(job, job_dir, files, out_dir)  # bucket checks fail before the calibration
    if job.get("recipe"):
        check_mix(job, job_dir, files, out_dir)  # so does a recipe that cannot be built from this model
    insp = list_layers(files["model"])
    write_json(out_dir / "inspect.json", {k: v for k, v in insp.items() if k != "metadata"})
    layers = quantizable(insp)
    print(f"[mqo] {len(layers)} quantizable layers in {Path(files['model']).name}", flush=True)

    print("[mqo] step: testing", flush=True)
    calibrate.run_calibration(job, job_dir, files, out_dir, layers)
    from . import measure

    report_path = measure.run_measure(job, job_dir, files, out_dir)
    report = read_json(report_path)
    report["run"]["duration_s"] = round(time.time() - t0, 1)
    write_json(report_path, report)

    if builds is not None:
        run_builds(builds, files, out_dir, report_path)
    if job.get("recipe"):
        build_and_verify(job, job_dir, files, out_dir, recipe_path_for(job, job_dir), report.get("baseline_step_ms"))
    return out_dir


def mixed_output_path(job: dict, recipe: dict, out_dir: Path, job_dir=None) -> Path:
    """Where the mixed model goes: ``output.model_dir`` (relative to the job file) or the run folder."""
    name = recipe.get("output_name") or "mixed.safetensors"
    model_dir = (job.get("output") or {}).get("model_dir")
    if not model_dir:
        return Path(out_dir) / name
    p = Path(model_dir)
    return (p if p.is_absolute() or job_dir is None else Path(job_dir) / p) / name


def _up_to_date(target: Path, recipe: dict, model_sha: str) -> bool:
    """Whether ``target`` was built from this recipe and this model (by its metadata)."""
    from . import build
    from .inspect_model import read_header

    if not target.is_file():
        return False
    try:
        meta = read_header(target)[0].get("__metadata__") or {}
    except Exception:
        return False
    return (meta.get("mqo_recipe_sha256") == build.recipe_sha256(recipe)
            and meta.get("mqo_model_sha256") == model_sha)


def _reusable_formats(built_before: bool) -> tuple:
    """The formats whose layers another build may copy from a finished file and get the bytes it would compute itself.
    int8 is always computed on the CPU; a file from before this run may have its w6a8 or nvfp4 from another device."""
    return ("int8_convrot",) if built_before else ("int8_convrot", "w6a8", "nvfp4")


REFERENCE_FORMATS = ("int8_convrot", "w6a8", "nvfp4")


def reference_formats(job: dict) -> list[str]:
    """``job.verify.references``: formats to also build all-layers and render; duplicates dropped.

    Raises ``ValueError`` for anything but a list of known formats, before any model is loaded.
    """
    raw = (job.get("verify") or {}).get("references")
    if raw is None:
        return []
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"verify.references must be a list of formats, got {raw!r}")
    out: list[str] = []
    for f in raw:
        if not isinstance(f, str) or f not in REFERENCE_FORMATS:
            raise ValueError(f"unknown verify.references format {f!r} (use one of {list(REFERENCE_FORMATS)})")
        if f not in out:
            out.append(f)
    return out


def reference_recipe(fmt: str, insp: dict, model_path, model_sha: str) -> dict:
    """The recipe of the all-``fmt`` reference: deterministic (no timestamps), so it can be reused."""
    stem = Path(model_path).stem
    layers = {l["name"]: fmt for l in quantizable(insp) if fmt in l["allowed"]}
    return {"schema": SCHEMA, "kind": "recipe",
            "model": {"name": Path(model_path).name, "sha256": model_sha},
            "mode": "reference", "default_format": "bf16", "layers": layers,
            "output_name": f"{stem}_mqo_all_{fmt}.safetensors"}


def _written_by_mqo(path: Path) -> bool:
    from .inspect_model import read_header

    try:
        return bool((read_header(path)[0].get("__metadata__") or {}).get("mqo_recipe_sha256"))
    except Exception:
        return False


def plan_references(job, job_dir, files, out_dir, mixed_target: Path, model_sha: str) -> list[dict]:
    """Recipes and paths of the reference models; refuses unsafe targets. Builds nothing."""
    fmts = reference_formats(job)
    if not fmts:
        return []
    insp = list_layers(files["model"])
    total = len(quantizable(insp))
    same = lambda a, b: Path(a).resolve() == Path(b).resolve()  # noqa: E731
    plans = []
    for fmt in fmts:
        recipe = reference_recipe(fmt, insp, files["model"], model_sha)
        target = mixed_output_path(job, recipe, out_dir, job_dir)
        if same(target, mixed_target):
            raise ValueError(f"the {fmt} reference would be written to the mixed model's path ({target}); "
                             "rename the recipe's output_name")
        if same(target, files["model"]):
            raise ValueError(f"the {fmt} reference would overwrite the source model ({target})")
        if target.exists() and not _written_by_mqo(target):
            raise ValueError(f"{target} exists and was not written by mqo; move it away so the {fmt} reference can be built")
        n = len(recipe["layers"])
        counts = {fmt: n}
        if total - n:
            counts["bf16"] = total - n
        plans.append({"format": fmt, "recipe": recipe, "path": target, "output_name": target.name, "layers": counts})
    return plans


def build_references(plans, files, sha_cache, reuse=None) -> None:
    """Build the planned references that are not there yet. ``reuse``: see :func:`mqo.build.build_model`."""
    from . import build

    for p in plans:
        if _up_to_date(p["path"], p["recipe"], p["recipe"]["model"]["sha256"]):
            continue
        summary = build.build_model(p["recipe"], files["model"], p["path"], sha_cache=sha_cache, reuse=reuse)
        print(f"[mqo] wrote {summary['out']} ({summary['bytes']} bytes)", flush=True)


def plan_mix(job, job_dir, files, out_dir, recipe_path, *, with_references: bool = True):
    """``(recipe, path, model_sha, references)`` of the mixed model and its references. Refuses unsafe targets;
    builds nothing."""
    from . import build

    recipe = build.load_recipe(recipe_path)
    target = mixed_output_path(job, recipe, out_dir, job_dir)
    build.refuse_source(files["model"], target)
    model_sha = file_sha256(files["model"], Path(out_dir) / "model.sha256.json")
    refs = plan_references(job, job_dir, files, out_dir, target, model_sha) if with_references else []
    return recipe, target, model_sha, refs


def check_mix(job, job_dir, files, out_dir) -> None:
    """Run every check of ``job["recipe"]`` that can fail early, before the calibration: the recipe is only built
    after it, and a wrong one would waste the whole measurement."""
    from . import build

    recipe, target, model_sha, _ = plan_mix(job, job_dir, files, out_dir, recipe_path_for(job, job_dir),
                                            with_references=_verify_enabled(job))
    if not _up_to_date(target, recipe, model_sha):
        build.check_model(recipe, model_sha, Path(files["model"]).name)
        build.resolve_assignments(recipe, list_layers(files["model"]))


def build_all(job, job_dir, files, out_dir, recipe_path, *, with_references: bool = True):
    """Build the mixed model and the references, all before any render.

    Returns ``(recipe, mixed_path, references)``; unsafe reference targets are refused before
    anything is built.
    """
    from . import build

    recipe, target, model_sha, refs = plan_mix(job, job_dir, files, out_dir, recipe_path, with_references=with_references)
    sha_cache = Path(out_dir) / "model.sha256.json"
    up_to_date = _up_to_date(target, recipe, model_sha)
    if not up_to_date:
        summary = build.build_model(recipe, files["model"], target, sha_cache=sha_cache)
        print(f"[mqo] wrote {summary['out']} ({summary['bytes']} bytes)", flush=True)
    build_references(refs, files, sha_cache, reuse={target: _reusable_formats(up_to_date)})
    return recipe, target, refs


def _verify_enabled(job: dict) -> bool:
    return bool((job.get("verify") or {}).get("enabled", False))


def build_and_verify(job, job_dir, files, out_dir, recipe_path, baseline_step_ms=None, *, do_verify=True) -> Path:
    from . import verify

    enabled = bool(do_verify and _verify_enabled(job))
    recipe, target, refs = build_all(job, job_dir, files, out_dir, recipe_path, with_references=enabled)
    if enabled:
        verify.run_verify(job, job_dir, files, recipe, target, out_dir, baseline_step_ms=baseline_step_ms,
                          references=refs)
    return target
