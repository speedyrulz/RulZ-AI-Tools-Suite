"""Command line: ``python -m mqo <command> ...``.

Commands: ``inspect``, ``calibrate``, ``measure``, ``build``, ``verify``, ``run``, ``depth``, ``blocks``,
``check-sources``, ``own-stop``, ``app``.
Paths inside a job.json are relative to the job file.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import __version__


def _print_json(obj) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False))


def cmd_node_packs(args) -> int:
    from contextlib import redirect_stdout
    from . import comfy_env, packs

    workflow = packs.read_workflow(args.workflow)
    sys.stdout.flush()
    saved_stdout = os.dup(1)
    try:
        os.dup2(2, 1)
        with redirect_stdout(sys.stderr):
            comfy_env.setup(args.comfy_root, "cpu", init_nodes=True, load_custom_nodes=True)
            import nodes
            result = packs.discover(args.comfy_root, workflow, nodes.NODE_CLASS_MAPPINGS)
            sys.stdout.flush()
    finally:
        sys.stdout.flush()
        os.dup2(saved_stdout, 1)
        os.close(saved_stdout)
    _print_json(result)
    # --check asks "can this ComfyUI run the workflow": only missing node types fail it. Pack problems are about
    # sending a pack, which an installed copy (the rental) never does again.
    if args.check and result["missing"]:
        print("missing node types: " + ", ".join(result["missing"]), file=sys.stderr)
        return 1
    return 0


def cmd_check_sources(args) -> int:
    from . import sources  # nothing heavy: this command must start fast

    results = sources.probe_sources([s.strip() for s in args.sources], use_tokens=args.tokens)
    _print_json({"schema": "mqo/1", "kind": "source-check", "sources": results})
    return 0


def cmd_inspect(args) -> int:
    from . import formats
    from .inspect_model import list_layers

    res = list_layers(args.model, strict=not args.all)
    if args.json:
        _print_json(res)
        return 0
    layers = res["layers"]
    q = [l for l in layers if len(l["allowed"]) > 1]
    print(f"{Path(args.model).name}: arch={res['arch']} dtype={res['orig_dtype']} "
          f"params={res['total_params']:,} bytes={res['total_bytes']:,}")
    print(f"{len(layers)} linear layers, {len(q)} quantizable; non-quantizable bytes {res['non_quantizable_bytes']:,}")
    for n in res["notes"]:
        print("note:", n)
    for l in layers[: args.limit]:
        b = l["bytes"]
        sizes = " ".join(f"{k}={v:,}" for k, v in b.items())
        tag = "" if len(l["allowed"]) > 1 else f"  [kept: {l['protected'] or 'no format fits'}]"
        print(f"  {l['name']:60s} {l['kind']:9s} {l['shape'][0]}x{l['shape'][1]}  {sizes}{tag}")
    if len(layers) > args.limit:
        print(f"  ... {len(layers) - args.limit} more (use --limit or --json)")
    totals = {f: sum(l["bytes"].get(f, l["bytes"][formats.BF16]) for l in q) for f in formats.QUANT_FORMATS}
    print("quantizable weights if all in one format:",
          ", ".join(f"{f}={v:,}" for f, v in totals.items()),
          f", bf16={sum(l['bytes'][formats.BF16] for l in q):,}")
    return 0


def _load(args):
    from .pipeline import load_job

    return load_job(args.job)


def cmd_calibrate(args) -> int:
    from . import calibrate, pipeline
    from .inspect_model import list_layers, quantizable, write_json

    job, job_dir = _load(args)
    files, out_dir = pipeline.prepare(job, job_dir, init_nodes=True)
    insp = list_layers(files["model"])
    write_json(out_dir / "inspect.json", {k: v for k, v in insp.items() if k != "metadata"})
    meta = calibrate.run_calibration(job, job_dir, files, out_dir, quantizable(insp))
    print(f"[mqo] calibration done: {len(meta['layers'])} layers, baseline_step_ms={meta['baseline_step_ms']}")
    return 0


def cmd_measure(args) -> int:
    from . import measure, pipeline

    job, job_dir = _load(args)
    files, out_dir = pipeline.prepare(job, job_dir, init_nodes=False)
    path = measure.run_measure(job, job_dir, files, out_dir)
    print(f"[mqo] wrote {path}")
    return 0


def cmd_build(args) -> int:
    from . import build, comfy_env

    comfy_env.ensure()
    sha_cache = args.sha_cache
    if sha_cache is None and args.report:  # the measurement noted its model's checksum beside the report
        beside = Path(args.report).parent / "model.sha256.json"
        sha_cache = beside if beside.is_file() else None
    known = {} if sha_cache is None else {"sha_cache": sha_cache}  # else left out: Model Merger's mqo_run.py fills it in
    summary = build.build_model(args.recipe, args.model, args.out, allow_unverified=args.allow_unverified,
                                report_path=args.report, **known,
                                progress=lambda msg, **k: print(msg, file=sys.stderr, flush=True))
    _print_json(summary)
    return 0


def cmd_verify(args) -> int:
    from . import pipeline, verify

    job, job_dir = _load(args)
    files, out_dir = pipeline.prepare(job, job_dir, init_nodes=True)
    recipe, target, refs = pipeline.build_all(job, job_dir, files, out_dir, Path(args.recipe))
    path = verify.run_verify(job, job_dir, files, recipe, target, out_dir, references=refs)
    print(f"[mqo] wrote {path}")
    return 0


def cmd_run(args) -> int:
    from . import pipeline

    job, job_dir = _load(args)
    target = pipeline.target_of(job)
    expected = os.environ.get("MQO_EXPECT_INSTANCE")  # the app started this job for that instance, and for nothing else
    if expected is not None:
        chosen = (job.get("vast") or {}).get("instance_id") if target == "instance" else None
        if args.force_local or chosen is None or isinstance(chosen, bool) or str(chosen) != expected.strip():
            raise ValueError(f"the job file was changed after this job was started for your instance {expected}, "
                             "so it was not run. Start it again.")
    out_dir = pipeline.run_dir_for(job, job_dir)
    if target == "instance" and not args.force_local:
        from .remote.own import run_own  # lazy, and it never loads the code that rents

        res = run_own(Path(args.job).resolve(), job, out_dir, dry_run=args.dry_run)
        print(f"[mqo] {res}")
        return 0
    if target == "vast" and not args.force_local:
        if not args.dry_run and os.environ.get("MQO_NO_RENT") == "1":  # the app started this job for this PC
            raise ValueError("the job file was changed to rent a vast.ai machine after this job was started for this PC, "
                             "so it was not run. Start it again.")
        from .remote.vast import run_vast  # lazy: only for vast jobs

        res = run_vast(Path(args.job).resolve(), job, out_dir, dry_run=args.dry_run)
        print(f"[mqo] {res}")
        return 0
    if args.dry_run:
        _print_json(pipeline.plan(job, job_dir))
        return 0
    out = pipeline.run_local(job, job_dir)
    print(f"[mqo] done: {out}")
    return 0


def cmd_own_stop(args) -> int:
    from .remote.own import own_stop

    return own_stop(args.state)


def cmd_app(args) -> int:
    from .app import server  # standard library only: the app may run on any Python

    if args.serve:
        return server.serve(args.port, open_window=not args.no_window)
    return server.launch(args.port, open_window=not args.no_window)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mqo", description="Model Quantization Optimizer")
    p.add_argument("--version", action="version", version=f"mqo {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("node-packs", help="identify custom packs used by an API workflow")
    s.add_argument("--comfy-root", required=True)
    s.add_argument("--workflow", required=True)
    s.add_argument("--check", action="store_true")
    s.set_defaults(fn=cmd_node_packs)

    s = sub.add_parser("check-sources", help="check that hf:/civitai: sources exist and can be fetched (no download)")
    s.add_argument("--tokens", action="store_true", help="send this PC's HF_TOKEN / CIVITAI_TOKEN with the checks (a rental gets only those from .env or the environment)")
    s.add_argument("sources", nargs="+", metavar="SOURCE")
    s.set_defaults(fn=cmd_check_sources)

    s = sub.add_parser("inspect", help="list the quantizable layers of a safetensors model")
    s.add_argument("model")
    s.add_argument("--json", action="store_true", help="print the full result as JSON")
    s.add_argument("--all", action="store_true", help="do not protect layers ComfyUI's quantizer skips")
    s.add_argument("--limit", type=int, default=40, help="layers to print (default 40)")
    s.set_defaults(fn=cmd_inspect)

    for name, fn, help_ in (("calibrate", cmd_calibrate, "run the workflow and capture layer inputs"),
                            ("measure", cmd_measure, "measure per-layer error/speed and write report.json")):
        s = sub.add_parser(name, help=help_)
        s.add_argument("job")
        s.set_defaults(fn=fn)

    s = sub.add_parser("build", help="apply a recipe.json to a model")
    s.add_argument("recipe")
    s.add_argument("--model", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--allow-unverified", action="store_true",
                   help="build even if the recipe has no model.sha256 (off by default)")
    s.add_argument("--report", default=None, help="report.json to check the recipe's report_sha256 against")
    s.add_argument("--sha-cache", default=None, metavar="FILE",
                   help="JSON file that keeps the model's sha256, so an unchanged model is not read again for it")
    s.set_defaults(fn=cmd_build)

    s = sub.add_parser("verify", help="render original vs mixed model and compare")
    s.add_argument("job")
    s.add_argument("--recipe", required=True)
    s.set_defaults(fn=cmd_verify)

    s = sub.add_parser("run", help="run the whole job (locally, on a vast.ai rental for target=vast, or on your own "
                                    "vast.ai instance for target=instance)")
    s.add_argument("job")
    s.add_argument("--force-local", action="store_true", help="run locally even if target is vast or instance")
    s.add_argument("--dry-run", action="store_true", help="print the plan without loading models")
    s.set_defaults(fn=cmd_run)

    s = sub.add_parser("own-stop", help="stop a job that still runs on your own vast.ai instance (never the instance)")
    s.add_argument("--state", required=True, metavar="FILE", help="the state file of that run (kind own_run)")
    s.set_defaults(fn=cmd_own_stop)

    from . import blocks, depth  # neither imports torch

    depth.add_parser(sub)
    blocks.add_parser(sub)

    s = sub.add_parser("app", help="open RulZ Model Quantization Optimizer, the app that launches and tracks jobs")
    s.add_argument("--port", type=int, default=8765, help="first port to try (default 8765)")
    s.add_argument("--no-window", action="store_true", help="do not open a window")
    s.add_argument("--serve", action="store_true", help="run the server in this process (else it starts in the background)")
    s.set_defaults(fn=cmd_app)
    return p


GUARDED = ("calibrate", "measure", "verify", "build", "run", "depth")


def _start_ram_guard(args) -> None:
    """Start the RAM guard for the commands that load models, unless the work is not local."""
    if args.command not in GUARDED or getattr(args, "dry_run", False):
        return
    local = None
    job_path = getattr(args, "job", None)
    if job_path:
        try:
            job = json.loads(Path(job_path).read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            return  # the command itself reports an unreadable job
        if not isinstance(job, dict):
            return
        if args.command == "run" and job.get("target") in ("vast", "instance") and not args.force_local:
            return
        local = job.get("local")
        if local is not None and not isinstance(local, dict):
            raise ValueError("job.local must be an object")
    from . import ramguard

    ramguard.start(local)


def utf8_output() -> None:
    """Write UTF-8 everywhere. To a pipe or file Windows would use cp1252: a character outside it would end the run,
    and the JSON results could not be read back as UTF-8."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
        except (AttributeError, OSError, ValueError):
            pass


def end_stdout() -> None:
    """Point stdout (the Python object and fd 1) at stderr once a command has printed its result.

    Node packs can leave background threads that keep printing after a command returns (ComfyUI-Manager fetches its
    node list and logs while the interpreter shuts down). Callers read some results, such as ``node-packs``, as the
    last thing on stdout, so nothing may follow them there. Only the process entry point calls this.
    """
    try:
        sys.stdout.flush()
    except (OSError, ValueError):
        pass
    try:
        os.dup2(2, 1)
    except OSError:
        pass
    sys.stdout = sys.stderr


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        _start_ram_guard(args)
        return int(args.fn(args) or 0)
    except KeyboardInterrupt:
        return 130
    except (ValueError, OSError, RuntimeError) as e:
        reason = getattr(e, "reason", "") if isinstance(e, RuntimeError) else ""  # vast.ai's own words (mqo.remote.vast)
        print(f"mqo: error: {e}" + (f": {reason}" if reason else ""), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
