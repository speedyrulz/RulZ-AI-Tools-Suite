"""The Compare page's Knockout: 2 to 8 entrants (a run's step each) meet in blind pairs until one is left. The rules
and the saved state, `<output root>/.rulz_knockout.json`, are here; knockout_card.py draws them.

The draw, the renders each two entrants can be heard on and the votes are saved. Who meets whom and who went on is worked
out from those every time, so there is no second copy that could disagree."""
from __future__ import annotations

import random
import secrets
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..prep import store
from . import statefile, votes

FILE = ".rulz_knockout.json"
VERSION = 1
MIN_ENTRANTS, MAX_ENTRANTS = 2, 8
SONGS = 3  # per match at most: the first to 2 wins
RESULTS = ("a", "b", "tie", "skip")  # skip: the song could not be played, it counts for neither side


def label(entrant: dict) -> str:
    return f"{entrant['run']} - step {entrant['step']}"


def spread(steps: list[int], count: int = MAX_ENTRANTS) -> list[int]:
    """Up to `count` of the steps, spread evenly, the first and the last included."""
    if len(steps) <= count:
        return list(steps)
    return [steps[round(i * (len(steps) - 1) / (count - 1))] for i in range(count)]


def pick_songs(pairs: list[tuple[str, int]]) -> list[tuple[str, int]]:
    """Up to SONGS of the (probe id, seed) pairs, every probe once before a probe comes back with another seed."""
    seen: dict[str, int] = {}
    ranked = []
    for i, (probe, seed) in enumerate(pairs):
        seen[probe] = seen.get(probe, 0) + 1
        ranked.append((seen[probe], i, (probe, seed)))
    return [pair for _, _, pair in sorted(ranked)[:SONGS]]


def _couple(a: int, b: int) -> str:
    return f"{min(a, b)}-{max(a, b)}"


def new(entrants: list[dict], pairs_of: Callable[[dict, dict], list[tuple[str, int]]],
        rng: random.Random | None = None) -> dict[str, Any]:
    """A fresh knockout. `pairs_of(a, b)` gives the (probe id, seed) pairs both entrants have a render for. A ValueError
    says why these entrants cannot play.

    The entrants are saved by step (the given order among equal steps), so that the tie-break is "the lower number"."""
    field = sorted(({"run": str(e["run"]), "step": int(e["step"])} for e in entrants), key=lambda e: e["step"])
    if not MIN_ENTRANTS <= len(field) <= MAX_ENTRANTS:
        raise ValueError(f"Tick {MIN_ENTRANTS} to {MAX_ENTRANTS} to start.")
    if any(e["step"] <= 0 for e in field):
        raise ValueError("Step 0 is the untrained model and cannot enter.")
    if len({(e["run"], e["step"]) for e in field}) != len(field):
        raise ValueError("An entrant is there twice.")
    pairs: dict[str, list] = {}
    for i, a in enumerate(field):
        for j in range(i + 1, len(field)):
            songs = pick_songs(pairs_of(a, field[j]))
            if not songs:
                raise ValueError(f"{label(a)} and {label(field[j])} have no probe render in common, so they cannot "
                                 "meet. Untick one of them.")
            pairs[_couple(i, j)] = [list(p) for p in songs]
    order = list(range(len(field)))
    (rng or random.Random()).shuffle(order)
    return {"id": secrets.token_hex(8), "entrants": field, "order": order, "pairs": pairs, "legs": []}


def progress(state: dict) -> dict[str, Any]:
    """Where the knockout stands: `{"matches", "total", "leg", "champion", "stuck"}`.

    `matches` are the ones decided or being played, in order; byes are not matches. `leg` is the song to vote on next
    (None at the end), `champion` the winning entrant's number, `stuck` True when no song of a match could be played."""
    order = state["order"]
    byes = 2 ** (len(order) - 1).bit_length() - len(order)
    waiting = list(order[:byes])
    first = [(order[i], order[i + 1]) for i in range(byes, len(order), 2)]
    matches: list[dict] = []
    out: dict[str, Any] = {"matches": matches, "total": len(order) - 1, "leg": None, "champion": None, "stuck": False}
    while first or len(waiting) >= 2:
        a, b = first.pop(0) if first else (waiting.pop(0), waiting.pop(0))
        number = len(matches)
        songs = [(str(p), int(s)) for p, s in state["pairs"][_couple(a, b)]]
        played = {(v["probe"], v["seed"]): v["winner"] for v in state["legs"] if v["match"] == number}
        results = list(played.values())
        match = {"a": a, "b": b, "wins_a": results.count("a"), "wins_b": results.count("b"),
                 "ties": results.count("tie"), "skipped": results.count("skip"), "winner": None, "tie_break": False}
        matches.append(match)
        left = [song for song in songs if song not in played]
        lead = match["wins_a"] - match["wins_b"]
        if abs(lead) > len(left):  # the songs left cannot change it
            match["winner"] = a if lead > 0 else b
        elif left:
            probe, seed = left[0]
            out["leg"] = {"match": number, "a": state["entrants"][a], "b": state["entrants"][b], "probe": probe,
                          "seed": seed, "song": len(played) + 1, "songs": len(songs)}
            return out
        elif match["skipped"] < len(played):  # level: the earlier step (or the earlier run of a race) goes on
            match["winner"], match["tie_break"] = min(a, b), True
        else:
            out["stuck"] = True
            return out
        waiting.append(match["winner"])
    out["champion"] = waiting[0]
    return out


def _check(state: dict) -> dict:
    """`state` when it is a knockout this module can play, else statefile.Damaged."""
    try:
        entrants = state["entrants"]
        if not (isinstance(state["id"], str) and MIN_ENTRANTS <= len(entrants) <= MAX_ENTRANTS
                and all(isinstance(e["run"], str) and isinstance(e["step"], int) for e in entrants)
                and sorted(state["order"]) == list(range(len(entrants)))
                and all(v["winner"] in RESULTS and isinstance(v["probe"], str) and isinstance(v["seed"], int)
                        and isinstance(v["match"], int) for v in state["legs"])):
            raise statefile.Damaged("not a knockout")
        for i in range(len(entrants)):
            for j in range(i + 1, len(entrants)):
                if not [(str(p), int(s)) for p, s in state["pairs"][_couple(i, j)]]:
                    raise statefile.Damaged("two entrants without a song")
    except (KeyError, TypeError, ValueError) as e:
        raise statefile.Damaged(str(e)) from e
    return state


def path(output_root: str | Path) -> Path:
    return Path(output_root) / FILE


def load(output_root: str | Path, notes: list[str] | None = None) -> dict | None:
    """The saved knockout, or None. A damaged file is kept under another name and `notes` says so. OSError when the
    file cannot be read or moved: it is then left as it is."""
    try:
        state = statefile.read(path(output_root), VERSION)
        return None if state is None else _check(state)
    except statefile.Damaged:
        name = statefile.set_aside(path(output_root))
        if notes is not None:
            notes.append(f"The saved knockout was damaged. It was kept as {name}.")
        return None


def unfinished(output_root: str | Path) -> bool:
    """Whether a knockout without a winner is saved. Never changes the file."""
    try:
        state = statefile.read(path(output_root), VERSION)
        return state is not None and progress(_check(state))["champion"] is None
    except (OSError, ValueError):
        return False


def start(output_root: str | Path, state: dict, notes: list[str] | None = None) -> None:
    """Save a new knockout. Only one is kept: a ValueError while there already is one."""
    Path(output_root).mkdir(parents=True, exist_ok=True)
    with store.dataset_lock(output_root):
        if load(output_root, notes) is not None:
            raise ValueError("A knockout is already saved: finish or discard it first.")
        statefile.write(path(output_root), VERSION, state)


def discard(output_root: str | Path, knockout_id: str | None = None, notes: list[str] | None = None) -> bool:
    """Delete the saved knockout. With `knockout_id`, only that one: False, and nothing is deleted, when another one is
    saved (started in another browser tab)."""
    Path(output_root).mkdir(parents=True, exist_ok=True)
    with store.dataset_lock(output_root):
        if knockout_id is not None:
            state = load(output_root, notes)
            if state is not None and state["id"] != knockout_id:
                return False
        path(output_root).unlink(missing_ok=True)
    return True


def vote(output_root: str | Path, leg: dict, result: str, notes: list[str] | None = None) -> None:
    """Save the answer to `leg` (progress()["leg"]): "a", "b", "tie" or "skip". A vote also goes into the Votes tally.
    Nothing happens when the saved knockout is not at that leg any more (a double click, or another browser tab)."""
    if result not in RESULTS:
        raise ValueError(f"result must be one of {RESULTS}")
    with store.dataset_lock(output_root):
        state = load(output_root, notes)
        if state is None or progress(state)["leg"] != leg:
            return
        if result != "skip":  # first: if it cannot be saved, the knockout stays at this leg
            votes.record(output_root, leg["a"], leg["b"], leg["probe"], leg["seed"], result, True, notes)
        state["legs"].append({"match": leg["match"], "probe": leg["probe"], "seed": leg["seed"], "winner": result})
        statefile.write(path(output_root), VERSION, state)
