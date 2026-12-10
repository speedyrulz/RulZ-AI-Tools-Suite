"""Glue: run every stage for each engine and build the results dict."""

from __future__ import annotations

import json
import re
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from posematch.contract import FORMAT_VERSION, PoseEngine, ScoreWeights, person_from_dict
from posematch.imageio import scan_images

from .analyse import EngineSession, analyse_images, path_key
from .bones import bone_length_stats, bone_table_stats
from .evaluate import InputFileError, evaluate_labels, evaluate_picks, three_way
from .rank import Scorer, baseline_2d_scorer, default_scorer, rank_references
from .report import write_report


def file_safe(engine_id: str) -> str:
    """An engine id made safe for use as a folder name."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", engine_id).strip("._") or "engine"


def load_picks(path: str | Path) -> dict[str, list[str]]:
    """Read a picks file: {input file name: [reference file names]}."""
    data = _read_json(path, "picks")
    if not isinstance(data, dict) or not all(
        isinstance(v, list) and all(isinstance(n, str) for n in v) for v in data.values()
    ):
        raise InputFileError(f"picks file {path}: expected {{input name: [reference names]}}")
    return data


def load_labels(path: str | Path) -> dict[str, Any]:
    """Read a labels file: front, back and mirrored_pairs."""
    data = _read_json(path, "labels")
    if not isinstance(data, dict):
        raise InputFileError(f"labels file {path}: expected a JSON object")
    for key in ("front", "back"):
        v = data.get(key, [])
        if not isinstance(v, list) or not all(isinstance(n, str) for n in v):
            raise InputFileError(f"labels file {path}: '{key}' must be a list of file names")
    pairs = data.get("mirrored_pairs", [])
    if not isinstance(pairs, list) or not all(
        isinstance(p, list) and len(p) == 2 and all(isinstance(n, str) for n in p) for p in pairs
    ):
        raise InputFileError(f"labels file {path}: 'mirrored_pairs' must be a list of [a, b] pairs")
    return data


def _read_json(path: str | Path, kind: str) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError) as exc:
        raise InputFileError(f"cannot read {kind} file {path}: {exc}") from exc


def precheck_names(
    picks: Mapping[str, Sequence[str]] | None,
    labels: Mapping[str, Any] | None,
    input_paths: Sequence[str],
    ref_paths: Sequence[str],
) -> None:
    """Raise InputFileError when picks or labels name files that are not scanned, or on duplicates."""
    dummy = {
        p: {"skipped": None, "ranked": [], "not_enough_body": list(ref_paths),
            "no_person": [], "unreadable": [], "engine_error": []}
        for p in input_paths
    }
    if picks is not None:
        evaluate_picks(dummy, picks, ref_paths=ref_paths)
    if labels is not None:
        evaluate_labels(dummy, labels, ref_paths=ref_paths)


def _counts(*saved: Mapping[str, Any]) -> dict[str, int]:
    c = {"total": 0, "ok": 0, "no_person": 0, "unreadable": 0, "engine_error": 0}
    for s in saved:
        for rec in s["images"].values():
            c["total"] += 1
            c[rec["status"]] += 1
    return c


def _timings(
    *saved: Mapping[str, Any], engine_load_s: float | None = None, detector_included: bool = True
) -> dict[str, Any]:
    # A box-fed engine is never called for an image the box source found nobody in: those
    # records carry zero times and would pull its averages down.
    timed = ("ok", "no_person") if detector_included else ("ok",)
    good = [r for s in saved for r in s["images"].values() if r["status"] in timed]
    secs = [r["analyse_s"] for r in good]
    loads = [r["load_s"] for r in good]
    if not secs:
        return {"images": 0, "median_s": None, "mean_s": None, "load_mean_s": None,
                "total_mean_s": None, "projected_2000_s": None, "engine_load_s": engine_load_s,
                "detector_included": detector_included}
    total_mean = statistics.fmean(a + b for a, b in zip(secs, loads))
    return {
        "images": len(secs),
        "median_s": statistics.median(secs),  # analysis only
        "mean_s": statistics.fmean(secs),  # analysis only
        "load_mean_s": statistics.fmean(loads),  # image decoding
        "total_mean_s": total_mean,  # decoding + analysis
        "projected_2000_s": total_mean * 2000,
        "engine_load_s": engine_load_s,  # model load time of this run, or None
        "detector_included": detector_included,  # False: boxes were given, times are pose only
    }


def run_bakeoff(
    engines: Sequence[PoseEngine],
    inputs_dir: str | Path,
    refs_dir: str | Path,
    out_dir: str | Path,
    *,
    picks: Mapping[str, Sequence[str]] | None = None,
    labels: Mapping[str, Any] | None = None,
    device: str = "cpu",
    top: int = 10,
    baseline_2d: bool = False,
    weights: ScoreWeights = ScoreWeights(),
    allow_mirror: bool = True,
    scorer: Scorer | None = None,
    baseline_scorer: Scorer | None = None,
    shared_boxes: bool = True,
    devices: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Analyse, rank, evaluate and write the report. Returns the results dict.

    With several engines and `shared_boxes`, the first engine runs its own person detector and
    every later engine analyses the same boxes (pose only). Two engines with the same
    engine_id raise ValueError, because they would write to the same folder.

    `devices` gives one device per engine, in the same order; None means `device` for all.
    """
    if devices is None:
        engine_devices = [device] * len(engines)
    else:
        engine_devices = list(devices)
        if len(engine_devices) != len(engines):
            raise ValueError(
                f"devices has {len(engine_devices)} entries for {len(engines)} engines"
            )
    dirs = [file_safe(e.engine_id) for e in engines]
    for i, e in enumerate(engines):
        for j in range(i):
            if engines[j].engine_id == e.engine_id or dirs[j] == dirs[i]:
                raise ValueError(
                    f"two engines share the engine_id {e.engine_id!r}; they would write to the "
                    "same folder"
                )
    out = Path(out_dir)
    input_files = [path_key(p) for p in scan_images(inputs_dir)]
    ref_files = [path_key(p) for p in scan_images(refs_dir)]
    precheck_names(picks, labels, input_files, ref_files)
    if scorer is None:
        default_scorer()  # fail now, before any analysis, if scoring is missing; built per engine below
    if baseline_2d and baseline_scorer is None:
        baseline_scorer = baseline_2d_scorer()

    engine_results: list[dict[str, Any]] = []
    source_in: dict[str, Any] | None = None
    source_ref: dict[str, Any] | None = None
    source_id: str | None = None
    for index, engine in enumerate(engines):
        edir = out / file_safe(engine.engine_id)
        engine_device = engine_devices[index]
        session = EngineSession(engine, engine_device)
        fed = shared_boxes and index > 0
        try:
            saved_in = analyse_images(
                engine, input_files, edir / "inputs.json", engine_device, session,
                boxes_from=source_in if fed else None,
            )
            saved_ref = analyse_images(
                engine, ref_files, edir / "refs.json", engine_device, session,
                boxes_from=source_ref if fed else None,
            )
        finally:
            session.close()
        if shared_boxes and index == 0:
            source_in, source_ref, source_id = saved_in, saved_ref, engine.engine_id
        variants = []
        # A passed-in scorer is used as given; the default one is built from this engine's flag.
        engine_scorer = (
            scorer if scorer is not None else default_scorer(bool(engine.has_joint_conf))
        )
        # Known only for the default scorer: what a passed-in scorer checks is its own business.
        check_skipped = scorer is None and not engine.has_joint_conf
        plans = [("3d", "3D score", engine_scorer)]
        if baseline_2d and baseline_scorer is not None:
            plans.append(("2d_baseline", "2D baseline", baseline_scorer))
        for vid, vlabel, fn in plans:
            ranking = rank_references(saved_in, saved_ref, fn, weights, allow_mirror)
            pick_res = evaluate_picks(ranking, picks, top, ref_files) if picks is not None else None
            label_res = evaluate_labels(ranking, labels, top, ref_files) if labels is not None else None
            verdicts = [r["passed"] for r in (pick_res, label_res) if r is not None]
            variants.append(
                {
                    "id": vid,
                    "label": vlabel,
                    "rankings": ranking,
                    "pass_bar": {
                        "picks": pick_res,
                        "labels": label_res,
                        "passed": three_way(verdicts) if verdicts else None,
                    },
                }
            )
        bone_people = [
            person_from_dict(rec["people"][0])
            for s in (saved_in, saved_ref)
            for rec in s["images"].values()
            if rec["status"] == "ok"
        ]
        table = getattr(engine, "bone_table", None)
        engine_results.append(
            {
                "engine_id": engine.engine_id,
                "dir": file_safe(engine.engine_id),
                "has_joint_conf": bool(engine.has_joint_conf),
                "front_back_check_skipped": bool(check_skipped),
                "device": engine_device,
                "counts": _counts(saved_in, saved_ref),
                "counts_inputs": _counts(saved_in),
                "counts_refs": _counts(saved_ref),
                "boxes_from": source_id if fed else None,
                "timings": _timings(
                    saved_in, saved_ref, engine_load_s=session.load_s, detector_included=not fed
                ),
                "peak_vram": "not measured",
                "bone_lengths": bone_length_stats(bone_people),
                "bone_table": bone_table_stats(bone_people, table) if table else None,
                "variants": variants,
            }
        )
    results: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "settings": {
            "top": top,
            "pose_weight": weights.pose,
            "facing_weight": weights.facing,
            "combine": weights.combine,
            "allow_mirror": allow_mirror,
            "baseline_2d": baseline_2d,
            "device": device,
            "devices": engine_devices,
        },
        "inputs": input_files,
        "refs": ref_files,
        "picks": {k: list(v) for k, v in picks.items()} if picks is not None else None,
        "labels": dict(labels) if labels is not None else None,
        "engines": engine_results,
    }
    paths = write_report(out, results)
    results["_paths"] = {k: str(v) for k, v in paths.items()}
    return results
