"""Blind-listening votes: `<output root>/.rulz_votes.json`, a list of votes, written atomically under the output
root's lock. Only blind votes count in the tally, and only the latest vote of each comparison."""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

from ..prep import store
from .settings import unique_aside

log = logging.getLogger(__name__)

VOTES_FILE = ".rulz_votes.json"
WINNERS = ("a", "b", "tie")


def votes_path(output_root: str | Path) -> Path:
    return Path(output_root) / VOTES_FILE


def _read(output_root: str | Path) -> tuple[list[dict], str]:
    """`(votes, status)`; status is "ok", "missing" (no file: an empty list is right), "corrupt" (not a JSON list) or
    "unreadable" (the file exists but cannot be read, e.g. permissions or a lock)."""
    try:
        data = json.loads(votes_path(output_root).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return [], "missing"
    except OSError:
        return [], "unreadable"
    except ValueError:
        return [], "corrupt"
    if not isinstance(data, list):
        return [], "corrupt"
    return [v for v in data if isinstance(v, dict)], "ok"


def load(output_root: str | Path) -> list[dict]:
    """All saved votes; a missing, damaged or unreadable file gives an empty list (reading never changes the file;
    `record` is the only writer and it protects a damaged file)."""
    return _read(output_root)[0]


def record(output_root: str | Path, a: dict, b: dict, probe: str, seed: int, winner: str, blind: bool,
           notes: list[str] | None = None) -> dict:
    """Append one vote. `a` and `b` are `{"run", "step"}`; `winner` is "a", "b" or "tie".

    A damaged votes file is moved aside to `.rulz_votes.json.corrupt-<time>` before the new vote starts a fresh one,
    and a sentence saying so is appended to `notes` (when given) for the caller to show. A file that exists but
    cannot be read raises OSError: the vote is not written, so no earlier vote is lost."""
    if winner not in WINNERS:
        raise ValueError(f"winner must be one of {WINNERS}")
    vote = {"a": {"run": str(a["run"]), "step": int(a["step"])}, "b": {"run": str(b["run"]), "step": int(b["step"])},
            "probe": str(probe), "seed": int(seed), "winner": winner, "blind": bool(blind), "time": time.time()}
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    with store.dataset_lock(root):
        votes, status = _read(root)
        if status == "unreadable":
            raise OSError(f"The votes file {votes_path(root)} cannot be read, so this vote was not saved "
                          "(earlier votes are untouched).")
        if status == "corrupt":
            aside = unique_aside(votes_path(root))  # never the name of an earlier kept copy
            try:
                os.rename(votes_path(root), aside)
            except OSError as e:
                raise OSError(f"The votes file {votes_path(root)} is damaged and could not be moved aside "
                              f"({e.strerror or type(e).__name__}), so this vote was not saved.") from e
            if notes is not None:
                notes.append(f"The votes file was damaged. It was kept as {aside.name} and this vote started a new one.")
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
