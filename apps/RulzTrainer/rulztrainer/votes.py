"""Blind-compare votes: `_votes.json` in the history folder, a list of votes, written atomically under a lock.

You compare two pictures of the same prompt and seed (two runs' or two checkpoints' probe images, or two Test LoRAs
contestants' pictures) with the sides shuffled and the names hidden, and vote X, Y, Same or Both bad. Only blind votes
count in the tally, and only the latest vote of each comparison. The votes also keep both sides' automatic scores at
vote time, so `agreement` can say how often each scorer picked the same winner as your eye.

A vote of "bad" (Both bad) counts as a loss for both sides and as the comparison's latest vote. Older Trainer versions
read only "a", "b" and "tie": for them a comparison whose latest vote is "bad" falls back to its earlier vote.

The file is never replaced when it exists but cannot be read: only a MISSING file counts as empty. A file that is
there and cannot be parsed is moved aside (`_votes.unreadable-<time>.json`) before the next vote or clear writes a new
one (`record_ex`, `clear_ex`); one that is only locked for a moment (Windows readers) is read again a few times, and a
write refuses (VotesUnreadable) when it stays locked.

An item is what gets compared: a run at a step ({"kind": "probe", "run", "step"}) or a Test LoRAs column
({"kind": "test", "test", "contestant", "strength"}). Standard library only (the lock is train_queue's)."""
from __future__ import annotations

import json
import logging
import os
import time
from contextlib import contextmanager
from pathlib import Path

from .train_queue import QueueLock

log = logging.getLogger(__name__)

VOTES_FILE = "_votes.json"  # a name starting with _ is skipped by history.list_runs
WINNERS = ("a", "b", "tie", "bad")
SCORERS = ("face", "body", "gold", "combined")
REPLACE_TRIES = 6  # on Windows a reader can briefly hold the file open
READ_TRIES = 5

_locks: dict[str, QueueLock] = {}
_moved: dict[str, str] = {}  # str(folder) -> the name of the last unreadable file moved aside in this process


class VotesUnreadable(Exception):
    """The votes file exists and cannot be read. `corrupt`: its text is not a list of votes (it can be moved aside);
    False: it stayed locked or unreadable for another reason (nothing is moved, nothing is written). `path` is the
    file."""

    def __init__(self, path, corrupt: bool, detail: str = ""):
        super().__init__(f"The votes file {Path(path).name} could not be read" + (f": {detail}" if detail else "."))
        self.path, self.corrupt, self.detail = Path(path), corrupt, detail


def _root(root) -> Path:
    if root is not None:
        return Path(root)
    from . import history

    return history.history_dir()


def votes_path(root=None) -> Path:
    return _root(root) / VOTES_FILE


class VotesBusy(VotesUnreadable):
    """The cross-process lock on the votes file could not be taken, so nothing was read for writing or written."""

    BUSY = "Your votes file is busy; nothing was saved."

    def __init__(self, path, detail: str = ""):
        super().__init__(path, False, detail)
        self.args = (self.BUSY,)


def _lock(root: Path) -> QueueLock:
    return _locks.setdefault(str(root.resolve()), QueueLock(root / "_votes.lock", strict=True))


@contextmanager
def _locked(base: Path):
    """The votes lock, really taken: a lock file that cannot be opened or locked is VotesBusy (QueueLock's default
    would go on without it, and two processes could then both rewrite the file)."""
    lock = _lock(base)
    try:
        lock.__enter__()
    except OSError as e:
        raise VotesBusy(base / VOTES_FILE, str(e)) from e
    try:
        yield
    finally:
        lock.__exit__(None, None, None)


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


def _read(path: Path) -> list[dict]:
    """The votes of the file. A missing file is []. A file that is there and cannot be read raises VotesUnreadable
    (corrupt: it was read and is not JSON or not a list; otherwise it stayed unreadable after READ_TRIES tries, which
    wait a little in between when Windows says PermissionError)."""
    text = None
    for attempt in range(READ_TRIES):
        try:
            text = path.read_text(encoding="utf-8")
            break
        except FileNotFoundError:
            return []
        except PermissionError as e:
            if attempt == READ_TRIES - 1:
                raise VotesUnreadable(path, False, str(e)) from e
            time.sleep(0.05 * (attempt + 1))
        except UnicodeDecodeError as e:
            raise VotesUnreadable(path, True, "it is not text") from e
        except OSError as e:
            raise VotesUnreadable(path, False, str(e)) from e
    try:
        data = json.loads(text)
    except ValueError as e:
        raise VotesUnreadable(path, True, "it is not JSON") from e
    if not isinstance(data, list):
        raise VotesUnreadable(path, True, "it is not a list of votes")
    return [v for v in data if isinstance(v, dict)]


def load(root=None) -> list[dict]:
    """All saved votes, leniently: a missing or unreadable file gives an empty list. The pages that must not show
    "no votes" for a file they could not read use `load_strict`."""
    try:
        return _read(votes_path(root))
    except VotesUnreadable:
        return []


def load_strict(root=None) -> list[dict]:
    """All saved votes; [] only for a MISSING file. A file that is there and cannot be read raises VotesUnreadable."""
    return _read(votes_path(root))


def moved_aside(root=None) -> str | None:
    """The name of the last unreadable votes file moved aside in this process (for the UI's message), else None."""
    return _moved.get(str(_root(root)))


def _move_aside(path: Path, base: Path) -> Path:
    """The unreadable file renamed to `_votes.unreadable-<YYYYmmdd-HHMMSS>.json` in its folder (a number added when
    that name is taken). Callers hold the lock."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    target = path.with_name(f"_votes.unreadable-{stamp}.json")
    n = 1
    while target.exists():
        n += 1
        target = path.with_name(f"_votes.unreadable-{stamp}-{n}.json")
    for attempt in range(REPLACE_TRIES):
        try:
            os.replace(path, target)
            break
        except PermissionError:
            if attempt == REPLACE_TRIES - 1:
                raise
            time.sleep(0.05 * (attempt + 1))
    _moved[str(base)] = target.name
    log.warning("The votes file %s could not be read; it was kept as %s and a new one was started.", path, target)
    return target


def _load_for_write(base: Path) -> tuple[list[dict], Path | None]:
    """(the votes, the file moved aside or None) for a writer that holds the lock. A file that cannot be parsed is
    moved aside and the writer starts from []; one that is only locked raises VotesUnreadable (nothing is replaced)."""
    path = base / VOTES_FILE
    try:
        return _read(path), None
    except VotesUnreadable as e:
        if not e.corrupt:
            raise
        try:
            return [], _move_aside(path, base)
        except OSError as oe:  # it cannot be kept, so it is not replaced
            raise VotesUnreadable(path, False, str(oe)) from oe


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


def record_ex(a: dict, b: dict, prompt: str, seed, winner: str, blind: bool, scores: dict | None = None,
              root=None) -> tuple[dict, Path | None]:
    """Append one vote. `a` and `b` are items; `winner` is "a", "b", "tie" or "bad" (both bad); `scores` is optionally
    {"a": {face, body, gold, combined}, "b": {...}} (the automatic scores of the two pictures). Returns (the vote, the
    unreadable file that was moved aside to make room, else None). Raises VotesUnreadable when the file is there, is
    only locked, and so cannot be added to."""
    if winner not in WINNERS:
        raise ValueError(f"winner must be one of {WINNERS}")
    vote = {"a": _clean_item(a), "b": _clean_item(b), "probe": str(prompt), "seed": seed, "winner": winner,
            "blind": bool(blind), "time": time.time()}
    clean = _clean_scores(scores)
    if clean:
        vote["scores"] = clean
    base = _root(root)
    with _locked(base):
        votes, kept = _load_for_write(base)
        votes.append(vote)
        _write(base / VOTES_FILE, votes)
    return vote, kept


def record(a: dict, b: dict, prompt: str, seed, winner: str, blind: bool, scores: dict | None = None,
           root=None) -> dict:
    """record_ex, returning only the vote."""
    return record_ex(a, b, prompt, seed, winner, blind, scores, root)[0]


def clear_ex(root=None) -> tuple[int, Path | None]:
    """Forget every vote. Returns (how many there were, the unreadable file moved aside, else None)."""
    base = _root(root)
    with _locked(base):
        votes, kept = _load_for_write(base)
        n = len(votes)
        _write(base / VOTES_FILE, [])
    return n, kept


def clear(root=None) -> int:
    """clear_ex, returning only the count."""
    return clear_ex(root)[0]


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
    """{item_key: {"wins", "losses", "ties", "bad", "item"}} from the blind votes, one count per comparison (the latest
    vote replaces earlier ones). A tie counts for both sides. Both bad counts as a loss for both sides and in `bad`."""
    out: dict[str, dict] = {}

    def row(item: dict) -> dict:
        return out.setdefault(item_key(item), {"wins": 0, "losses": 0, "ties": 0, "bad": 0, "item": item})

    for v in latest_blind(votes):
        a, b = v["a"], v["b"]
        if v["winner"] == "tie":
            row(a)["ties"] += 1
            row(b)["ties"] += 1
        elif v["winner"] == "bad":
            for side in (a, b):
                r = row(side)
                r["losses"] += 1
                r["bad"] += 1
        else:
            win, lose = (a, b) if v["winner"] == "a" else (b, a)
            row(win)["wins"] += 1
            row(lose)["losses"] += 1
    return out


def agreement(votes: list[dict]) -> dict[str, dict]:
    """{scorer: {"n", "agree", "share"}}: over the blind votes that picked a side (not Same, not Both bad) where both
    sides have that score, how often the higher-scored side is the one you picked. A vote where the scorer scored both
    the same is not counted. share is None when n is 0."""
    out = {k: {"n": 0, "agree": 0, "share": None} for k in SCORERS}
    for v in latest_blind(votes):
        if v["winner"] in ("tie", "bad") or not isinstance(v.get("scores"), dict):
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
