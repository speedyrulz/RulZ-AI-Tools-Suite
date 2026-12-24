"""Command line: python -m posematch [--data-dir DIR] library|prune|index ...

Exit codes: 0 ok, 2 bad arguments or input, 1 a failure the user must fix (a model that cannot
load, a data folder that is in use or has another version). A traceback only for bugs.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import signal
import sqlite3
import sys
import tempfile
from pathlib import Path
from typing import Sequence

from posematch.contract import ScoreWeights
from posematch.engine.registry import create_engine, engine_names
from posematch.engine.errors import NotEnoughVramError
from posematch.engine.runner import InProcessRunner
from posematch.engine.worker_client import EngineWorker
from posematch.imageio import ImageReadError
from posematch.library import datadir
from posematch.library.index import IndexSummary, index_library
from posematch.library.lock import LockHeldError
from posematch.library.maintenance import prune, remove_library
from posematch.library.query import analyse_input
from posematch.library.rank import GROUP_ORDER, GROUP_TITLES, RankResult, rank_library, require_library
from posematch.scoring import facing_of
from posematch.library.store import (
    LibraryError,
    LibraryNotFound,
    NoLibraryData,
    SourceError,
    add_sources,
    list_libraries,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m posematch", description=__doc__)
    p.add_argument(
        "--data-dir", metavar="DIR",
        help="the app's data folder (default: %%LOCALAPPDATA%%\\RulZ Pose and Body Match)",
    )
    sub = p.add_subparsers(dest="command", required=True)

    lib = sub.add_parser("library", help="manage libraries")
    lsub = lib.add_subparsers(dest="library_command", required=True)
    add = lsub.add_parser("add", help="create a library if needed and add folders or files")
    add.add_argument("name")
    add.add_argument("paths", nargs="+", metavar="PATH")
    add.add_argument("--no-subfolders", action="store_true", help="do not include subfolders")
    lsub.add_parser("list", help="list libraries, their sources and how much is analysed")
    rem = lsub.add_parser("remove", help="remove a library and the saved data only it used")
    rem.add_argument("name")

    sub.add_parser("prune", help="delete saved data that no library uses any more")

    idx = sub.add_parser("index", help="analyse the new or changed images of a library")
    idx.add_argument("name")
    idx.add_argument("--engine", required=True, help=f"one of: {', '.join(engine_names())}")
    idx.add_argument("--device", default="cpu")
    idx.add_argument("--in-process", action="store_true",
                     help="run the engine inside this command, not in a worker process (debugging)")

    rk = sub.add_parser(
        "rank", help="rank a library's references against an input image (writes nothing)"
    )
    rk.add_argument("image", metavar="IMAGE", help="the input image")
    rk.add_argument("--library", required=True, metavar="NAME")
    rk.add_argument("--engine", required=True, help=f"one of: {', '.join(engine_names())}")
    rk.add_argument("--device", default="cpu")
    rk.add_argument("--in-process", action="store_true",
                    help="run the engine inside this command, not in a worker process (debugging)")
    rk.add_argument("--person", type=int, default=0, metavar="N",
                    help="which person of the input image to use, 0 = most prominent (default 0)")
    rk.add_argument("--top", type=int, default=20, metavar="N",
                    help="how many ranked references to print (default 20)")
    rk.add_argument("--pose-weight", type=float, default=0.5)
    rk.add_argument("--facing-weight", type=float, default=0.5)
    rk.add_argument("--combine", choices=("average", "product"), default="average")
    rk.add_argument("--no-mirror", action="store_true", help="do not try mirrored references")
    rk.add_argument("--json", metavar="FILE", help="also write the full result to this file")
    return p


def _error(message: str, code: int) -> int:
    print(f"error: {message}", file=sys.stderr)
    return code


def _make_runner(args: argparse.Namespace):
    """The runner for index and rank: an engine worker process, or with --in-process the
    engine inside this command. Nothing is started or loaded yet. ValueError: unknown engine."""
    create_engine(args.engine)  # fail on an unknown name before anything else
    if args.in_process:
        return InProcessRunner(create_engine(args.engine), args.device)
    return EngineWorker(args.engine, args.device)


def _exc_text(exc: BaseException) -> str:
    """`TypeName: message`; the runners' exceptions already read that way."""
    if hasattr(exc, "type_name"):  # EngineLoadError, EngineAnalyseError and its subclasses
        text = str(exc)
    else:
        text = f"{type(exc).__name__}: {exc}"
    # A crashed worker's message carries its last error lines: keep the output to one line.
    return " / ".join(part.strip() for part in text.splitlines() if part.strip())


def _vram_text(exc: NotEnoughVramError, device: str) -> str:
    """One line: the card, free MiB, needed MiB, and every card's free MiB when known."""
    card = exc.card_name or device
    free = "unknown" if exc.free_mib is None else f"{exc.free_mib} MiB"
    need = "unknown" if exc.need_mib is None else f"{exc.need_mib} MiB"
    text = (f"not enough VRAM on {card!r} while {exc.phase}: {free} free, {need} needed "
            f"({exc.message})")
    if exc.cards:
        text += "; free memory per card: " + ", ".join(f"{n}: {m} MiB" for n, m in exc.cards)
    return " ".join(text.split())


def _cmd_add(data_dir: Path, args: argparse.Namespace) -> int:
    result = add_sources(data_dir, args.name, args.paths, recursive=not args.no_subfolders)
    if result.created:
        print(f"created library {args.name.strip()!r}")  # as it is stored
    for s in result.added:
        extra = "" if s.kind == "file" else (" (with subfolders)" if s.recursive else " (no subfolders)")
        print(f"added {s.kind}: {s.path}{extra}")
    for s in result.existing:
        print(f"already in the library, unchanged: {s.path}")
    print("nothing was scanned or analysed; run index to do that")
    return 0


def _cmd_list(data_dir: Path) -> int:
    libraries = list_libraries(data_dir)
    if not libraries:
        print("no libraries")
        return 0
    for lib in libraries:
        print(f"{lib.name}  (created {lib.created_utc})")
        for s in lib.sources:
            extra = "" if s.kind == "file" else (", subfolders" if s.recursive else ", no subfolders")
            print(f"  source [{s.kind}{extra}]: {s.path}")
        print(f"  files: {lib.members} (as of the last index run)")
        for engine_id, n in lib.valid_by_engine.items():
            print(f"  analysed with {engine_id}: {n} of {lib.members}")
    return 0


def _cmd_remove(data_dir: Path, args: argparse.Namespace) -> int:
    r = remove_library(data_dir, args.name)
    pr = r.pruned
    print(
        f"removed library {r.name!r} ({r.sources} sources); deleted {pr.files} file records, "
        f"{pr.analyses} analyses, {pr.people} people, {pr.thumbnails} thumbnails"
        + _failed_thumbs(pr)
    )
    print("no image file was touched")
    return 0


def _failed_thumbs(pr) -> str:
    """The note for thumbnails that could not be deleted (for example open in another program)."""
    if not pr.thumbnails_failed:
        return ""
    return f" ({pr.thumbnails_failed} could not be deleted; run prune again later)"


def _cmd_prune(data_dir: Path) -> int:
    pr = prune(data_dir)
    print(
        f"deleted {pr.files} file records, {pr.analyses} analyses, {pr.people} people, "
        f"{pr.thumbnails} thumbnails" + _failed_thumbs(pr)
    )
    print("no image file was touched")
    return 0


def _describe(summary: IndexSummary) -> list[str]:
    a = summary.analysed
    lines = [
        f"{summary.members} files in the library; {summary.already_valid} already analysed",
        f"analysed now: {summary.analysed_now} ({a['ok']} ok, {a['no_person']} no person, "
        f"{a['unreadable']} unreadable, {a['engine_error']} engine errors)",
    ]
    for path in summary.missing_sources:
        lines.append(f"warning: source is missing, its files were kept as they were: {path}")
    for path, problem in summary.incomplete_sources:
        lines.append(
            f"warning: source could not be listed completely, the images that were found "
            f"were added, and files no longer seen were kept: {path} ({problem})"
        )
    if summary.not_listed:
        lines.append(f"{summary.not_listed} files were skipped because they could not be reached")
    for path in summary.unusable_names:
        lines.append(f"warning: skipped, its name has a character that cannot be saved; rename it: {path}")
    if summary.thumbnails_failed:
        lines.append(f"warning: {summary.thumbnails_failed} thumbnails could not be written")
    load = "not loaded" if summary.model_load_s is None else f"{summary.model_load_s:.2f} s"
    lines.append(f"time: {summary.seconds:.1f} s; model load: {load}")
    return lines


def _cmd_index(data_dir: Path, args: argparse.Namespace) -> int:
    try:
        runner = _make_runner(args)
    except ValueError as exc:  # unknown engine name
        return _error(str(exc), 2)
    stop = {"asked": False}

    def on_sigint(signum, frame):
        if stop["asked"]:
            raise KeyboardInterrupt
        stop["asked"] = True
        print("stopping after the current image (press Ctrl+C again to stop at once)", flush=True)

    def on_progress(done, total, path, status):
        if status == "ok":
            n = status.people
            detail = f"ok, {n} {'person' if n == 1 else 'people'}"
        elif status == "engine_error":
            detail = f"engine error ({status.error})"
        elif status == "unreadable":
            detail = f"unreadable ({status.error})"
        else:
            detail = "no person"
        print(f"[{done}/{total}] {path}: {detail}", flush=True)

    try:
        previous = signal.signal(signal.SIGINT, on_sigint)
    except ValueError:  # not the main thread: no handler, Ctrl+C is not ours to catch
        previous = None
    try:
        summary = index_library(
            data_dir, args.name, runner=runner,
            should_stop=lambda: stop["asked"], on_progress=on_progress,
        )
    except Exception as exc:
        streak = getattr(exc, "engine_error_streak", None)
        if streak is not None:
            return _error(
                f"stopped after {streak} engine errors in a row; the last one: "
                f"{_exc_text(exc)}. The images finished before were saved; "
                f"run index again to resume", 1,
            )
        if isinstance(exc, NotEnoughVramError):
            return _error(_vram_text(exc, args.device), 1)
        engine_id = getattr(exc, "engine_load_failure", None)
        if engine_id is None:
            raise
        return _error(
            f"engine {engine_id} could not be loaded on device {args.device!r}: "
            f"{_exc_text(exc)}", 1,
        )
    finally:
        try:
            runner.close()  # ends the worker process, which frees its VRAM
        finally:
            if previous is not None:
                signal.signal(signal.SIGINT, previous)
    for line in _describe(summary):
        print(line)
    if summary.stopped:
        print("stopped; run index again to resume")
    return 0


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f}"


def _print_rank(args, result: RankResult, person_count: int, query_facing) -> None:
    q = "facing unknown" if query_facing is None else (
        f"{query_facing.label}, yaw {query_facing.yaw_deg:.0f} deg"
    )
    print(f"input: {args.image}")
    print(f"person {args.person} of {person_count}: {q}")
    print(f"engine: {result.engine_id}")
    print(f"library: {result.library} ({result.members} files)")
    print(f"scoring took {result.scoring_seconds:.2f} s for {result.scored} references")
    shown = result.ranked[: args.top]
    if shown:
        print(f"ranked: {len(result.ranked)} (showing {len(shown)})")
    for place, e in enumerate(shown, start=1):
        parts = [f"pose {_fmt(e.pose)} / facing {_fmt(e.facing)}"]
        if e.mirrored:
            parts.append("mirrored")
        parts.append(f"{e.limbs_compared}/10 limbs")
        parts.append(e.reference_facing or "facing unknown")
        line = f"{place:>3}. {e.total:.1f}  {e.path}  " + ", ".join(parts)
        if e.facing_uncertain:
            line += " (facing uncertain)"
        print(line)
    for name in GROUP_ORDER:
        entries = result.groups.get(name, [])
        if not entries:
            continue
        print(f"{GROUP_TITLES[name]}: {len(entries)}")
        for e in entries[:10]:
            print(f"  {e.path}")
        if len(entries) > 10:
            print(f"  ... and {len(entries) - 10} more")
    if result.scored == 0 and result.other_engines:
        others = ", ".join(result.other_engines)
        print(
            f"this library was analysed with {others}; run index {result.library} "
            f"--engine ... or rank with that engine"
        )


def _write_json_text(fh, payload: dict, *, ensure_ascii: bool) -> None:
    pieces = json.JSONEncoder(indent=2, allow_nan=False, ensure_ascii=ensure_ascii).iterencode(payload)
    while batch := "".join(itertools.islice(pieces, 8192)):
        fh.write(batch.encode("utf-8"))
    fh.write(b"\n")


def _write_json(path: str, payload: dict) -> None:
    """Written piece by piece: the text of a large library is several hundred MB in one string."""
    target = Path(path)
    fd, tmp = tempfile.mkstemp(dir=target.parent if str(target.parent) else ".",
                               prefix=target.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            try:
                _write_json_text(fh, payload, ensure_ascii=False)
            except UnicodeEncodeError:  # half a UTF-16 pair in a file name: written as an escape
                fh.seek(0)
                fh.truncate()
                _write_json_text(fh, payload, ensure_ascii=True)
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _cmd_rank(data_dir: Path, args: argparse.Namespace) -> int:
    if not (math.isfinite(args.pose_weight + args.facing_weight)
            and args.pose_weight >= 0 and args.facing_weight >= 0
            and args.pose_weight + args.facing_weight > 0):
        return _error(
            "--pose-weight and --facing-weight must be finite numbers of a sensible size that are "
            "not negative, and not both zero", 2,
        )
    if args.top < 1:
        return _error("--top must be at least 1", 2)
    if args.person < 0:
        return _error("--person must be at least 0", 2)
    try:
        create_engine(args.engine)
    except ValueError as exc:
        return _error(str(exc), 2)
    try:
        require_library(data_dir, args.library)
    except NoLibraryData as exc:
        return _error(str(exc), 2)  # LibraryNotFound is handled by main (exit 2)
    if args.json:
        if not args.json.lower().endswith(".json"):
            return _error(f"--json: the file name {args.json!r} must end in .json", 2)
        if not Path(args.json).parent.is_dir():
            return _error(f"--json: the folder of {args.json!r} does not exist", 2)
        if os.path.normcase(os.path.realpath(args.json)) == os.path.normcase(
            os.path.realpath(args.image)
        ):
            return _error("--json: that is the input image itself; it would be overwritten", 2)
    engine = runner = _make_runner(args)
    try:
        try:
            found = analyse_input(runner, args.image)
        except ImageReadError as exc:
            return _error(str(exc), 2)
        except Exception as exc:
            if isinstance(exc, NotEnoughVramError):
                return _error(_vram_text(exc, args.device), 1)
            if getattr(exc, "engine_load_failure", None) is not None:
                return _error(
                    f"engine {engine.engine_id} could not be loaded on device {args.device!r}: "
                    f"{_exc_text(exc)}", 1,
                )
            return _error(f"the engine failed on the input image: {_exc_text(exc)}", 1)
        if not found.people:
            return _error("no person found in the input image", 1)
        if args.person >= len(found.people):
            n = len(found.people)
            return _error(
                f"--person {args.person}: only {n} {'person was' if n == 1 else 'people were'} "
                f"found in the input image", 2,
            )
    finally:
        runner.close()  # before the ranking: the model is not needed for it
    query = found.people[args.person]
    weights = ScoreWeights(args.pose_weight, args.facing_weight, args.combine)
    result = rank_library(
        data_dir, args.library, engine.engine_id, engine.has_joint_conf, query,
        weights=weights, allow_mirror=not args.no_mirror,
    )
    query_facing = facing_of(query, has_joint_conf=engine.has_joint_conf)
    _print_rank(args, result, len(found.people), query_facing)
    if args.json:
        payload = result.to_dict()
        payload["input"] = {
            "path": str(args.image), "person": args.person, "people_found": len(found.people),
            "facing": None if query_facing is None else {
                "label": query_facing.label, "yaw_deg": query_facing.yaw_deg,
                "pitch_deg": query_facing.pitch_deg, "uncertain": query_facing.uncertain,
            },
        }
        _write_json(args.json, payload)
        print(f"wrote {args.json}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        # A redirected stream on Windows may be cp1252 with strict errors: a path with other
        # characters must not crash the output.
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(errors="backslashreplace")
            except (ValueError, OSError):
                pass
    args = build_parser().parse_args(argv)  # argparse exits with 2 on bad arguments
    if args.data_dir is not None and not args.data_dir.strip():
        # An unset variable in a script: neither the default folder nor the current one is meant.
        return _error("--data-dir is empty", 2)
    try:
        data_dir = Path(args.data_dir) if args.data_dir is not None else datadir.default_data_dir()
        if args.command == "library":
            if args.library_command == "add":
                return _cmd_add(data_dir, args)
            if args.library_command == "list":
                return _cmd_list(data_dir)
            return _cmd_remove(data_dir, args)
        if args.command == "prune":
            return _cmd_prune(data_dir)
        if args.command == "rank":
            return _cmd_rank(data_dir, args)
        return _cmd_index(data_dir, args)
    except (SourceError, LibraryNotFound) as exc:
        return _error(str(exc), 2)
    except (LibraryError, LockHeldError, OSError, sqlite3.Error) as exc:
        return _error(str(exc), 1)


if __name__ == "__main__":
    sys.exit(main())
