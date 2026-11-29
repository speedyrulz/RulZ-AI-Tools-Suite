"""Blind-listening votes: `<output root>/.rulz_votes.json`, a list of votes, written atomically under the output
root's lock. Only blind votes count in the tally, and only the latest vote of each comparison."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from ..prep import store

log = logging.getLogger(__name__)

VOTES_FILE = ".rulz_votes.json"
WINNERS = ("a", "b", "tie")


def votes_path(output_root: str | Path) -> Path:
    return Path(output_root) / VOTES_FILE


def load(output_root: str | Path) -> list[dict]:
    """All saved votes; a missing or unreadable file gives an empty list."""
    try:
        data = json.loads(votes_path(output_root).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [v for v in data if isinstance(v, dict)] if isinstance(data, list) else []


def record(output_root: str | Path, a: dict, b: dict, probe: str, seed: int, winner: str, blind: bool) -> dict:
    """Append one vote. `a` and `b` are `{"run", "step"}`; `winner` is "a", "b" or "tie"."""
    if winner not in WINNERS:
        raise ValueError(f"winner must be one of {WINNERS}")
    vote = {"a": {"run": str(a["run"]), "step": int(a["step"])}, "b": {"run": str(b["run"]), "step": int(b["step"])},
            "probe": str(probe), "seed": int(seed), "winner": winner, "blind": bool(blind), "time": time.time()}
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    with store.dataset_lock(root):
        votes = load(root)
        votes.append(vote)
        store.atomic_write(votes_path(root), json.dumps(votes, indent=1).encode("utf-8"))
    return vote


def _side(v: dict, key: str) -> tuple[str, int]:
    return str(v[key]["run"]), int(v[key]["step"])


def tally(output_root: str | Path) -> dict[tuple[str, int], dict[str, int]]:
    """`{(run, step): {"wins", "losses", "ties"}}` from the blind votes. One count per comparison (the two renders,
    probe and seed, whichever side each was on): the latest vote replaces earlier ones."""
    latest: dict[tuple, dict] = {}
    for v in load(output_root):  # the file is in time order
        try:
            if not v.get("blind") or v.get("winner") not in WINNERS:
                continue
            sides = tuple(sorted([_side(v, "a"), _side(v, "b")]))
            latest[(sides, str(v["probe"]), int(v["seed"]))] = v
        except (KeyError, TypeError, ValueError):
            continue
    result: dict[tuple[str, int], dict[str, int]] = {}

    def row(key: tuple[str, int]) -> dict[str, int]:
        return result.setdefault(key, {"wins": 0, "losses": 0, "ties": 0})

    for v in latest.values():
        a, b = _side(v, "a"), _side(v, "b")
        if v["winner"] == "tie":
            row(a)["ties"] += 1
            row(b)["ties"] += 1
        else:
            win, lose = (a, b) if v["winner"] == "a" else (b, a)
            row(win)["wins"] += 1
            row(lose)["losses"] += 1
    return result
