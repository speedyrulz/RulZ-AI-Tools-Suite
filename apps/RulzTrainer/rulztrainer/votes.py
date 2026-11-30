"""Blind-compare votes: `_votes.json` in the history folder, a list of votes, written atomically under a lock.

You compare two pictures of the same prompt and seed (two runs' or two checkpoints' probe images, or two Test LoRAs
contestants' pictures) with the sides shuffled and the names hidden, and vote X, Y or Same. Only blind votes count in
the tally, and only the latest vote of each comparison. The votes also keep both sides' automatic scores at vote
time, so `agreement` can say how often each scorer picked the same winner as your eye.

An item is what gets compared: a run at a step ({"kind": "probe", "run", "step"}) or a Test LoRAs column
({"kind": "test", "test", "contestant", "strength"}). Standard library only (the lock is train_queue's)."""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

from .train_queue import QueueLock

log = logging.getLogger(__name__)

VOTES_FILE = "_votes.json"  # a name starting with _ is skipped by history.list_runs
WINNERS = ("a", "b", "tie")
SCORERS = ("face", "body", "gold", "combined")
REPLACE_TRIES = 6  # on Windows a reader can briefly hold the file open

_locks: dict[str, QueueLock] = {}


def _root(root) -> Path:
    if root is not None:
        return Path(root)
    from . import history

    return history.history_dir()


def votes_path(root=None) -> Path:
    return _root(root) / VOTES_FILE


def _lock(root: Path) -> QueueLock:
    return _locks.setdefault(str(root.resolve()), QueueLock(root / "_votes.lock"))


def probe_item(run_id: str, step: int) -> dict:
    return {"kind": "probe", "run": str(run_id), "step": int(step)}


def test_item(test_id: str, contestant: str, strength: float) -> dict:
    return {"kind": "test", "test": str(test_id), "contestant": str(contestant), "strength": float(strength)}


def item_key(item: dict) -> str:
    """A stable text for an item (sorted keys), the same for the same thing whichever way it was built."""
    return json.dumps(item, sort_keys=True, separators=(",", ":"))


def _clean_item(item: dict) -> dict:
    if item.get("kind") == "test":
        return test_item(item["test"], item["contestant"], item["strength"])
    return probe_item(item["run"], item["step"])


def _clean_scores(scores) -> dict | None:
    if not isinstance(scores, dict):
        return None
    out = {}
    for side in ("a", "b"):
        s = scores.get(side)
        if isinstance(s, dict):
            out[side] = {k: float(s[k]) for k in SCORERS
                         if isinstance(s.get(k), (int, float)) and not isinstance(s.get(k), bool)}
    return out or None


def load(root=None) -> list[dict]:
    """All saved votes; a missing or broken file gives an empty list."""
    try:
        data = json.loads(votes_path(root).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [v for v in data if isinstance(v, dict)] if isinstance(data, list) else []


def _write(path: Path, votes: list[dict]) -> None:
    """The file written whole (callers hold the lock): a temporary file, then os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(votes, indent=1), encoding="utf-8")
        for attempt in range(REPLACE_TRIES):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if attempt == REPLACE_TRIES - 1:
                    raise
                time.sleep(0.05 * (attempt + 1))
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def record(a: dict, b: dict, prompt: str, seed, winner: str, blind: bool, scores: dict | None = None,
           root=None) -> dict:
    """Append one vote. `a` and `b` are items; `winner` is "a", "b" or "tie"; `scores` is optionally
    {"a": {face, body, gold, combined}, "b": {...}} (the automatic scores of the two pictures). Returns the vote."""
    if winner not in WINNERS:
        raise ValueError(f"winner must be one of {WINNERS}")
    vote = {"a": _clean_item(a), "b": _clean_item(b), "probe": str(prompt), "seed": seed, "winner": winner,
            "blind": bool(blind), "time": time.time()}
    clean = _clean_scores(scores)
    if clean:
        vote["scores"] = clean
    base = _root(root)
    with _lock(base):
        votes = load(base)
        votes.append(vote)
        _write(base / VOTES_FILE, votes)
    return vote


def clear(root=None) -> int:
    """Forget every vote. Returns how many there were."""
    base = _root(root)
    with _lock(base):
        n = len(load(base))
        _write(base / VOTES_FILE, [])
    return n


def comparison_key(v: dict) -> tuple:
    """What a vote is about: the two items (sorted, so the sides' order does not matter), the prompt and the seed."""
    sides = sorted([item_key(v["a"]), item_key(v["b"])])
    return (tuple(sides), str(v["probe"]), json.dumps(v.get("seed")))


def _valid(v: dict) -> bool:
    return (v.get("blind") is True and v.get("winner") in WINNERS and isinstance(v.get("a"), dict)
            and isinstance(v.get("b"), dict) and "probe" in v)


def latest_blind(votes: list[dict]) -> list[dict]:
    """The blind votes that count: the latest of each comparison (the file is in time order)."""
    latest: dict[tuple, dict] = {}
    for v in votes:
        try:
            if _valid(v):
                latest[comparison_key(v)] = v
        except (KeyError, TypeError, ValueError):
            continue
    return list(latest.values())


def tally(votes: list[dict]) -> dict[str, dict]:
    """{item_key: {"wins", "losses", "ties", "item"}} from the blind votes, one count per comparison (the latest vote
    replaces earlier ones). A tie counts for both sides."""
    out: dict[str, dict] = {}

    def row(item: dict) -> dict:
        return out.setdefault(item_key(item), {"wins": 0, "losses": 0, "ties": 0, "item": item})

    for v in latest_blind(votes):
        a, b = v["a"], v["b"]
        if v["winner"] == "tie":
            row(a)["ties"] += 1
            row(b)["ties"] += 1
        else:
            win, lose = (a, b) if v["winner"] == "a" else (b, a)
            row(win)["wins"] += 1
            row(lose)["losses"] += 1
    return out


def agreement(votes: list[dict]) -> dict[str, dict]:
    """{scorer: {"n", "agree", "share"}}: over the blind, non-tie votes where both sides have that score, how often
    the higher-scored side is the one you picked. A vote where the scorer scored both the same is not counted.
    share is None when n is 0."""
    out = {k: {"n": 0, "agree": 0, "share": None} for k in SCORERS}
    for v in latest_blind(votes):
        if v["winner"] == "tie" or not isinstance(v.get("scores"), dict):
            continue
        sa, sb = v["scores"].get("a"), v["scores"].get("b")
        if not isinstance(sa, dict) or not isinstance(sb, dict):
            continue
        for k in SCORERS:
            x, y = sa.get(k), sb.get(k)
            if not isinstance(x, (int, float)) or not isinstance(y, (int, float)) or x == y:
                continue
            out[k]["n"] += 1
            if (x > y) == (v["winner"] == "a"):
                out[k]["agree"] += 1
    for r in out.values():
        r["share"] = r["agree"] / r["n"] if r["n"] else None
    return out
