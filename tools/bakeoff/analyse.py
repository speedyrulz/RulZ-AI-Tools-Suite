"""Stage a: run an engine over a list of images and save the joints."""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from posematch.contract import FORMAT_VERSION, PoseEngine, person_to_dict
from posematch.engine.prominence import sort_by_prominence
from posematch.engine.session import EngineSession  # noqa: F401  (re-exported: tools.bakeoff.analyse.EngineSession)
from posematch.imageio import ImageReadError, load_image

SAVE_EVERY = 20


def path_key(path: str | Path) -> str:
    """The key used in saved files: absolute path with forward slashes."""
    return Path(path).absolute().as_posix()


def write_json_atomic(path: Path, data: Any) -> None:
    """Write JSON through a temporary file in the same folder, then os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, allow_nan=False)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def load_saved(path: Path) -> dict[str, Any]:
    """Read a saved analysis file."""
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _load_previous(saved_path: Path, engine_id: str) -> tuple[dict[str, Any], str | None]:
    """The records of an earlier run and its top-level "boxes_from" (None for old files)."""
    if not saved_path.exists():
        return {}, None
    try:
        old = load_saved(saved_path)
    except (OSError, ValueError):
        return {}, None
    if (
        not isinstance(old, dict)
        or old.get("format_version") != FORMAT_VERSION
        or old.get("engine_id") != engine_id
        or not isinstance(old.get("images"), dict)
    ):
        return {}, None
    return old["images"], old.get("boxes_from")


NO_BOXES_ERROR = "no boxes: the box source engine failed on this image"
SOURCE_UNREADABLE_ERROR = "the box source engine could not read this image"


def _source_plan(source: Mapping[str, Any] | None) -> tuple[str, list[list[float]] | None]:
    """What a box-fed run does with one image, from the box source's record of it.

    Returns (kind, boxes): "boxes" (analyse these boxes), "no_person", "unreadable" (source could
    not read it) or "no_boxes" (the source failed or has no record).
    """
    if source is None:
        return "no_boxes", None
    status = source.get("status")
    if status == "ok":
        boxes = [[float(v) for v in person["bbox"]] for person in source.get("people", [])]
        if boxes:
            return "boxes", boxes
        return "no_person", None
    if status == "no_person":
        return "no_person", None
    if status == "unreadable":
        return "unreadable", None
    return "no_boxes", None


MAX_CONSECUTIVE_ENGINE_ERRORS = 5


def analyse_images(
    engine: PoseEngine,
    paths: Sequence[str | Path],
    saved_path: str | Path,
    device: str = "cpu",
    session: EngineSession | None = None,
    *,
    boxes_from: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Analyse `paths` with `engine` and save the result to `saved_path` (JSON).

    A first pass carries over every previous record (same engine_id and format version) whose
    size and mtime_ns still match, except "engine_error" records, which are tried again. Only
    the rest is analysed, so an interruption keeps all still-valid records. Entries for files not
    in `paths` are dropped. The file is rewritten atomically every 20 analysed images and at the
    end.

    An exception from `engine.analyse` on one image is recorded as status "engine_error" and the
    run goes on; five in a row re-raise the last one.

    The engine is loaded through an EngineSession, only when an image needs it, and outside the
    per-image error handling and the analyse timer: a load error stops the run at once and is
    never recorded as an "engine_error", and `analyse_s` never includes the load. With
    `session=None` a session is created here and closed at the end (also on errors); a session
    passed in is used and left open for the caller to close. The saved "engine_load_s" is the
    load time if this call loaded the engine, else null.

    With `boxes_from` (the saved result of a box source engine for the same paths), the engine
    does not detect people: each image is analysed with the source's boxes, in the source's order
    (no re-sorting), and the engine must return one person per box, else the image is an
    "engine_error". A source "no_person" gives "no_person" without calling the engine; a source
    failure or missing record gives "engine_error" ("no boxes ...") without calling or loading
    the engine and without counting toward the five-in-a-row stop. The file records "boxes_from"
    (the source's engine_id or null) and each record its "boxes" (or null); a previous record is
    reused only if both match.
    """
    own_session = session is None
    if session is None:
        session = EngineSession(engine, device)
    saved = Path(saved_path)
    previous, previous_boxes_from = _load_previous(saved, engine.engine_id)
    source_id = None if boxes_from is None else boxes_from.get("engine_id")
    source_images: Mapping[str, Any] = {} if boxes_from is None else boxes_from.get("images", {})
    if previous_boxes_from != source_id:
        previous = {}
    result: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "engine_id": engine.engine_id,
        "has_joint_conf": bool(engine.has_joint_conf),
        "device": device,
        "engine_load_s": None,
        "boxes_from": source_id,
        "images": {},
    }
    images: dict[str, Any] = result["images"]
    todo: list[tuple[str, Path, int, int, str, list[list[float]] | None]] = []
    seen: set[str] = set()
    for p in paths:
        key = path_key(p)
        if key in seen:
            continue
        seen.add(key)
        try:
            st = os.stat(p)
            size, mtime_ns = st.st_size, st.st_mtime_ns
        except OSError as exc:
            images[key] = _record(0, 0, 0, 0, "unreadable", f"cannot stat file: {exc}", 0.0, 0.0, [])
            continue
        if boxes_from is None:
            kind, want_boxes = "own", None
        else:
            kind, want_boxes = _source_plan(source_images.get(key))
        old = previous.get(key)
        if (
            old
            and old.get("size") == size
            and old.get("mtime_ns") == mtime_ns
            and old.get("status") != "engine_error"
            and old.get("boxes") == want_boxes
            and old.get("plan", "own") == kind
        ):
            old.setdefault("boxes", None)
            old.setdefault("plan", "own")
            images[key] = old
        else:
            todo.append((key, Path(p), size, mtime_ns, kind, want_boxes))

    done = 0
    failures = 0
    try:
        for key, p, size, mtime_ns, kind, want_boxes in todo:
            t0 = time.perf_counter()
            if kind == "no_person":
                images[key] = _record(size, mtime_ns, 0, 0, "no_person", None, 0.0, 0.0, [])
            elif kind == "no_boxes":
                images[key] = _record(
                    size, mtime_ns, 0, 0, "engine_error", NO_BOXES_ERROR, 0.0, 0.0, []
                )
            else:
                try:
                    rgb = load_image(p)
                except ImageReadError as exc:
                    images[key] = _record(
                        size, mtime_ns, 0, 0, "unreadable", str(exc), time.perf_counter() - t0, 0.0, []
                    )
                    rgb = None
                if rgb is None:
                    pass
                elif kind == "unreadable":
                    height, width = rgb.shape[:2]
                    images[key] = _record(
                        size, mtime_ns, width, height, "engine_error", SOURCE_UNREADABLE_ERROR,
                        time.perf_counter() - t0, 0.0, [],
                    )
                else:
                    failures = _analyse_one(
                        engine, session, result, images, key, rgb, size, mtime_ns,
                        time.perf_counter() - t0, want_boxes, failures,
                    )
            images[key]["plan"] = kind
            images[key]["boxes"] = want_boxes
            done += 1
            if done % SAVE_EVERY == 0:
                write_json_atomic(saved, result)
    finally:
        try:
            if own_session:
                session.close()
        finally:
            write_json_atomic(saved, result)
    return result


def _analyse_one(
    engine: PoseEngine, session: EngineSession, result: dict[str, Any], images: dict[str, Any],
    key: str, rgb: Any, size: int, mtime_ns: int, load_s: float,
    boxes: list[list[float]] | None, failures: int,
) -> int:
    """Analyse one decoded image and record it. Returns the new consecutive-failure count."""
    height, width = rgb.shape[:2]
    was_loaded = session.load_s is not None
    session.ensure_loaded()
    if not was_loaded:
        result["engine_load_s"] = session.load_s
    t1 = time.perf_counter()
    try:
        if boxes is None:
            people = engine.analyse(rgb)
            analyse_s = time.perf_counter() - t1
            people = sort_by_prominence(people, width, height)
        else:
            people = list(engine.analyse(rgb, boxes=[tuple(b) for b in boxes]))
            analyse_s = time.perf_counter() - t1
            if len(people) != len(boxes):
                raise EngineBoxCountError(
                    f"engine returned {len(people)} people for {len(boxes)} boxes"
                )
    except Exception as exc:
        failures += 1
        images[key] = _record(
            size, mtime_ns, width, height, "engine_error",
            f"{type(exc).__name__}: {exc}", load_s, time.perf_counter() - t1, [],
            boxes,
        )
        if failures >= MAX_CONSECUTIVE_ENGINE_ERRORS:
            raise
    else:
        failures = 0
        images[key] = _record(
            size, mtime_ns, width, height,
            "ok" if people else "no_person", None, load_s, analyse_s,
            [person_to_dict(person) for person in people], boxes,
        )
    return failures


class EngineBoxCountError(RuntimeError):
    """The engine returned a different number of people than boxes it was given."""


def _record(
    size: int, mtime_ns: int, width: int, height: int, status: str, error: str | None,
    load_s: float, analyse_s: float, people: list[dict[str, Any]],
    boxes: list[list[float]] | None = None,
) -> dict[str, Any]:
    return {
        "size": size,
        "mtime_ns": mtime_ns,
        "width": width,
        "height": height,
        "status": status,
        "error": error,
        "load_s": float(load_s),
        "analyse_s": float(analyse_s),
        "people": people,
        "boxes": boxes,
        "plan": "own",
    }
