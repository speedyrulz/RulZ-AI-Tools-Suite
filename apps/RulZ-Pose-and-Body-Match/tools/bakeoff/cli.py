"""Command line: python -m tools.bakeoff --engines fake --inputs DIR --refs DIR --out DIR"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Sequence

from posematch.contract import ScoreWeights
from posematch.engine.registry import create_engine, engine_names

from .evaluate import InputFileError
from .pipeline import file_safe, load_labels, load_picks, run_bakeoff
from .rank import ScorerUnavailable


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m tools.bakeoff", description=__doc__)
    p.add_argument(
        "--engines", nargs="+", required=True,
        help=f"engine names ({', '.join(engine_names())}); with several engines the first one "
        "supplies the person boxes unless --own-detectors is given",
    )
    p.add_argument("--inputs", required=True, help="folder of input images")
    p.add_argument("--refs", required=True, help="folder of reference images")
    p.add_argument("--out", required=True, help="output folder")
    p.add_argument("--picks", help="JSON file: {input name: [best reference names]}")
    p.add_argument("--labels", help="JSON file: front, back, mirrored_pairs")
    p.add_argument("--device", default="cpu", help="device of every engine without --engine-device")
    p.add_argument(
        "--engine-device", action="append", default=[], metavar="NAME=DEVICE",
        help="device of one engine named in --engines, for example nlf-l=\"RTX 4060 Ti\"; "
        "repeatable",
    )
    p.add_argument("--top", type=int, default=10)
    p.add_argument("--baseline-2d", action="store_true", help="also rank with the 2D baseline scorer")
    p.add_argument("--pose-weight", type=float, default=0.5)
    p.add_argument("--facing-weight", type=float, default=0.5)
    p.add_argument("--combine", choices=("average", "product"), default="average")
    p.add_argument(
        "--own-detectors", action="store_true",
        help="with several engines, let each engine find the people itself",
    )
    p.add_argument("--no-mirror", action="store_true", help="do not allow mirrored matches")
    return p


def _tri(value: bool | None) -> str:
    return "not checked" if value is None else ("ok" if value else "FAIL")


def _summary(results: dict[str, Any]) -> str:
    lines = []
    for e in results["engines"]:
        c, t = e["counts"], e["timings"]
        med = "-" if t["median_s"] is None else f"{t['median_s']:.3f}"
        mean = "-" if t["mean_s"] is None else f"{t['mean_s']:.3f}"
        dec = "-" if t["load_mean_s"] is None else f"{t['load_mean_s']:.3f}"
        load = "not loaded this run" if t["engine_load_s"] is None else f"{t['engine_load_s']:.2f} s"
        proj = "-" if t["projected_2000_s"] is None else f"{t['projected_2000_s'] / 60:.1f} min"
        pose_only = (
            f" (pose only, boxes from {e['boxes_from']})" if e.get("boxes_from") else ""
        )
        lines.append(
            f"engine {e['engine_id']}{pose_only}: {c['total']} images, {c['ok']} ok, {c['no_person']} no person, "
            f"{c['unreadable']} unreadable, {c['engine_error']} engine errors; analysis median {med} s, mean {mean} s per image; "
            f"decoding mean {dec} s; model load: {load}; "
            f"2,000 images (decoding included) would take about {proj}"
        )
        for v in e["variants"]:
            pb = v["pass_bar"]
            none_text = "not checked" if (pb["picks"] or pb["labels"]) else "no picks or labels given"
            verdict = {None: none_text, True: "PASS", False: "FAIL"}[pb["passed"]]
            lines.append(f"  [{v['label']}] {verdict}")
            if pb["picks"]:
                for name, info in pb["picks"]["inputs"].items():
                    lines.append(
                        f"    {name}: {info['in_top']}/{info['picks']} picks in top "
                        f"{pb['picks']['top']} ({_tri(info['passed']).replace('ok', 'pass')})"
                    )
            if pb["labels"]:
                lb = pb["labels"]
                # A part with no labels given passes by default: say so, not "ok".
                front_back, mirrored = (
                    _tri(part["passed"]) if part["applicable"] else "no labels"
                    for part in (lb["front_back"], lb["mirrored"])
                )
                lines.append(f"    front/back: {front_back}; mirrored pairs: {mirrored}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        # Redirected output on Windows may be cp1252 with strict errors: a file name with other
        # characters must not end the run after all the work is done.
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(errors="backslashreplace")
            except (ValueError, OSError):
                pass
    args = build_parser().parse_args(argv)  # argparse exits with 2 on bad arguments
    for label, folder in (("--inputs", args.inputs), ("--refs", args.refs)):
        if not Path(folder).is_dir():
            print(f"error: {label} {folder!r} is not a folder", file=sys.stderr)
            return 2
    if args.top < 1:
        print("error: --top must be at least 1", file=sys.stderr)
        return 2
    weights_in = (args.pose_weight, args.facing_weight)
    if not all(math.isfinite(w) and w >= 0 for w in weights_in) or sum(weights_in) <= 0:
        print(
            "error: --pose-weight and --facing-weight must be finite numbers that are not "
            "negative, and not both zero",
            file=sys.stderr,
        )
        return 2
    names = [n for item in args.engines for n in map(str.strip, item.split(",")) if n]
    if not names:
        print("error: --engines names no engine", file=sys.stderr)
        return 2
    own_devices: dict[str, str] = {}
    for item in args.engine_device:
        name, sep, dev = item.partition("=")
        name, dev = name.strip(), dev.strip()
        if not sep or not name or not dev:
            print(f"error: --engine-device {item!r} must look like NAME=DEVICE", file=sys.stderr)
            return 2
        if name not in names:
            print(
                f"error: --engine-device names {name!r}, which is not in --engines "
                f"({', '.join(names)})",
                file=sys.stderr,
            )
            return 2
        own_devices[name] = dev
    devices = [own_devices.get(n, args.device) for n in names]
    try:
        engines = [create_engine(n) for n in names]
        picks = load_picks(args.picks) if args.picks else None
        labels = load_labels(args.labels) if args.labels else None
    except (ValueError, InputFileError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    folders = [file_safe(e.engine_id) for e in engines]
    if len(set(folders)) < len(folders):
        print("error: --engines names the same engine more than once", file=sys.stderr)
        return 2
    weights = ScoreWeights(args.pose_weight, args.facing_weight, args.combine)
    try:
        results = run_bakeoff(
            engines, args.inputs, args.refs, args.out,
            picks=picks, labels=labels, device=args.device, top=args.top,
            baseline_2d=args.baseline_2d, weights=weights, allow_mirror=not args.no_mirror,
            shared_boxes=not args.own_detectors, devices=devices,
        )
    except InputFileError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ScorerUnavailable as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        # A model that cannot load (missing package or file, unsupported device) is the
        # caller's to fix: one line, no traceback. Anything else is a bug and keeps its traceback.
        engine_id = getattr(exc, "engine_load_failure", None)
        if engine_id is None:
            raise
        failed_device = next(
            (d for e, d in zip(engines, devices) if e.engine_id == engine_id), args.device
        )
        print(
            f"error: engine {engine_id} could not be loaded on device {failed_device!r}: "
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1
    print(_summary(results))
    print(f"report: {results['_paths']['report']}")
    return 0
