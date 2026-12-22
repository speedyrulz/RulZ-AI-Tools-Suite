"""Stage c: check a ranking against the user's own picks and labels (the pass bar)."""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

from .names import file_name

PICK_FRACTION_PERCENT = 80  # at least 80% of the picks, rounded up, must be in the top


class InputFileError(ValueError):
    """The picks or labels refer to files that are not there, or names are not unique."""


_file_name = file_name
GROUPS = ("not_enough_body", "no_person", "unreadable", "engine_error")


def _repeats(names: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    dup: dict[str, None] = {}
    for n in names:
        if n in seen:
            dup[n] = None
        seen.add(n)
    return list(dup)


def three_way(values: Iterable[bool | None]) -> bool | None:
    """False if any value is False, else None if any is None, else True."""
    vals = list(values)
    if any(v is False for v in vals):
        return False
    if any(v is None for v in vals):
        return None
    return True


def name_index(paths: Iterable[str], what: str) -> dict[str, str]:
    """File name -> path. Two paths with the same file name raise InputFileError."""
    index: dict[str, str] = {}
    clashes: dict[str, list[str]] = {}
    for p in sorted(paths):
        name = _file_name(p)
        if name in index:
            clashes.setdefault(name, [index[name]]).append(p)
        else:
            index[name] = p
    if clashes:
        lines = "; ".join(f"{n}: {', '.join(ps)}" for n, ps in sorted(clashes.items()))
        raise InputFileError(f"two {what} files have the same name, so picks by name are unclear: {lines}")
    return index


def _all_ref_paths(ranking: Mapping[str, Mapping[str, Any]]) -> set[str]:
    found: set[str] = set()
    for entry in ranking.values():
        found.update(r["path"] for r in entry["ranked"])
        for key in GROUPS:
            found.update(entry.get(key, []))
    return found


def _check_names(missing: Sequence[str], where: str, kind: str) -> None:
    if missing:
        raise InputFileError(f"{where}: no {kind} file with these names: {', '.join(sorted(set(missing)))}")


def _locate(entry: Mapping[str, Any], ref_path: str) -> tuple[int | None, str]:
    """(1-based rank or None, group) of a reference in one input's result."""
    if entry["skipped"]:
        return None, f"input_{entry['skipped']}"
    for i, r in enumerate(entry["ranked"], start=1):
        if r["path"] == ref_path:
            return i, "ranked"
    for group in GROUPS:
        if ref_path in entry.get(group, []):
            return None, group
    return None, "not_found"


def evaluate_picks(
    ranking: Mapping[str, Mapping[str, Any]],
    picks: Mapping[str, Sequence[str]],
    top: int = 10,
    ref_paths: Iterable[str] | None = None,
) -> dict[str, Any]:
    """For each input: how many of the user's picks are in the top `top`. Passes at 80%+."""
    in_index = name_index(ranking.keys(), "input")
    refs = set(ref_paths) if ref_paths is not None else _all_ref_paths(ranking)
    ref_index = name_index(refs, "reference")
    _check_names([n for n in picks if n not in in_index], "picks file", "input")
    _check_names(
        [n for names in picks.values() for n in names if n not in ref_index],
        "picks file", "reference",
    )
    per_input: dict[str, Any] = {}
    for name, ref_names in picks.items():
        entry = ranking[in_index[name]]
        repeated = _repeats(ref_names)
        if repeated:
            raise InputFileError(
                f"picks file: {name} lists the same reference more than once: {', '.join(repeated)}"
            )
        wanted = list(ref_names)
        hits, missed = 0, []
        for rn in wanted:
            rank, group = _locate(entry, ref_index[rn])
            if rank is not None and rank <= top:
                hits += 1
            else:
                missed.append({"reference": rn, "rank": rank, "group": group})
        needed = (PICK_FRACTION_PERCENT * len(wanted) + 99) // 100
        per_input[name] = {
            "input": in_index[name],
            "picks": len(wanted),
            "in_top": hits,
            "needed": needed,
            "passed": hits >= needed if wanted else None,  # no picks: nothing was checked
            "missed": missed,
        }
    checked = [v["passed"] for v in per_input.values() if v["picks"]]
    return {
        "top": top,
        "inputs": per_input,
        "passed_inputs": sum(1 for v in per_input.values() if v["passed"]),
        "total_inputs": len(checked),  # those with picks
        "passed": all(checked) if checked else None,
    }


def evaluate_labels(
    ranking: Mapping[str, Mapping[str, Any]],
    labels: Mapping[str, Any],
    top: int = 10,
    ref_paths: Iterable[str] | None = None,
) -> dict[str, Any]:
    """The front/back rule and the mirrored-pair rule."""
    in_index = name_index(ranking.keys(), "input")
    refs = set(ref_paths) if ref_paths is not None else _all_ref_paths(ranking)
    ref_index = name_index(refs, "reference")
    front = list(labels.get("front", []))
    back = list(labels.get("back", []))
    pairs = [list(p) for p in labels.get("mirrored_pairs", [])]
    known = set(in_index) | set(ref_index)
    _check_names([n for n in front + back if n not in known], "labels file", "input or reference")
    for p in pairs:
        if len(p) != 2:
            raise InputFileError(f"labels file: a mirrored pair needs two file names, got {p}")
    _check_names([n for p in pairs for n in p if n not in known], "labels file", "input or reference")
    if _repeats(front):
        raise InputFileError(f"labels file: repeated in 'front': {', '.join(_repeats(front))}")
    if _repeats(back):
        raise InputFileError(f"labels file: repeated in 'back': {', '.join(_repeats(back))}")
    both = [n for n in front if n in set(back)]
    if both:
        raise InputFileError(f"labels file: listed in both 'front' and 'back': {', '.join(both)}")
    pair_keys = [frozenset(p) for p in pairs]
    dup_pairs = [list(pairs[i]) for i, k in enumerate(pair_keys) if k in pair_keys[:i]]
    if dup_pairs:
        raise InputFileError(f"labels file: mirrored pair listed twice: {dup_pairs}")

    violations: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    checked = 0
    for names, opposite, rule in ((front, back, "front_input_has_back_reference"),
                                  (back, front, "back_input_has_front_reference")):
        for name in names:
            if name not in in_index:
                continue
            entry = ranking[in_index[name]]
            if entry["skipped"]:
                skipped.append({"input": name, "reason": entry["skipped"]})
                continue
            checked += 1
            for i, r in enumerate(entry["ranked"][:top], start=1):
                if _file_name(r["path"]) in opposite:
                    violations.append({"input": name, "reference": _file_name(r["path"]), "rank": i, "rule": rule})
    fb_applicable = bool(front or back)
    if violations:
        fb_passed: bool | None = False
    elif checked == 0 and fb_applicable:
        fb_passed = None
    else:
        fb_passed = True

    pair_results: list[dict[str, Any]] = []
    for a, b in pairs:
        directions = [(x, y) for x, y in ((a, b), (b, a)) if x in in_index and y in ref_index]
        if not directions:
            raise InputFileError(
                f"labels file: mirrored pair [{a}, {b}] needs one input file and one reference file"
            )
        options: list[dict[str, Any]] = []
        for x, y in directions:
            entry = ranking[in_index[x]]
            if entry["skipped"]:
                options.append({"pair": [a, b], "input": x, "reference": y, "rank": None,
                                "group": f"input_{entry['skipped']}", "found": False,
                                "mirrored": False, "passed": None,
                                "reason": f"input {entry['skipped']}"})
                continue
            rank, group = _locate(entry, ref_index[y])
            mirrored = rank is not None and bool(entry["ranked"][rank - 1]["mirrored"])
            options.append({"pair": [a, b], "input": x, "reference": y, "rank": rank,
                            "group": group, "found": rank is not None, "mirrored": mirrored,
                            "passed": mirrored, "reason": None})
        pair_results.append(
            next((o for o in options if o["passed"] is True), None)
            or next((o for o in options if o["passed"] is False), None)
            or options[0]
        )

    pairs_passed = three_way(p["passed"] for p in pair_results) if pairs else True
    parts: list[bool | None] = []
    if fb_applicable:
        parts.append(fb_passed)
    if pairs:
        parts.append(pairs_passed)
    return {
        "top": top,
        "front_back": {"applicable": fb_applicable, "inputs_checked": checked,
                       "violations": violations, "skipped": skipped, "passed": fb_passed},
        "mirrored": {"applicable": bool(pairs), "pairs": pair_results, "passed": pairs_passed},
        "passed": three_way(parts) if parts else None,
    }
