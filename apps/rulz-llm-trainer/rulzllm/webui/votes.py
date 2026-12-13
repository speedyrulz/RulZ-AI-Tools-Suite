"""Blind A/B votes for probe comparisons: `<job>/votes.json`, written atomically.

Modeled on RulZ Music Trainer's `votes.py`, scoped per run folder (`<job>/votes.json`). Sides are shuffled per probe
and per vote using `secrets`, and each stored vote records both what was shown on the left/right and which checkpoint
won, so the tally maps every blind vote back to the actual checkpoint pair.
"""
from __future__ import annotations

import json
import os
import secrets
import threading
import time
import uuid
from pathlib import Path

VOTES_FILE = "votes.json"
CHOICES = ("left", "right", "tie")
WINNERS = ("a", "b", "tie")

_write_lock = threading.Lock()


def votes_path(job_dir: str | Path) -> Path:
    return Path(job_dir) / VOTES_FILE


def shuffle_sides(step_a: int, step_b: int) -> tuple[int, int]:
    """Return `(shown_left, shown_right)` for blind voting using `secrets`."""
    return (int(step_b), int(step_a)) if secrets.randbelow(2) else (int(step_a), int(step_b))


def resolve_vote(choice: str, shown_left: int, shown_right: int, step_a: int, step_b: int) -> tuple[str, int | None]:
    """Map a blind choice ("left", "right", "tie") back to `(winner, winner_step)` where `winner` is "a", "b" or "tie"."""
    if choice not in CHOICES:
        raise ValueError(f"choice must be one of {CHOICES}")
    if choice == "tie":
        return "tie", None
    chosen = int(shown_left) if choice == "left" else int(shown_right)
    if chosen == int(step_a):
        return "a", chosen
    if chosen == int(step_b):
        return "b", chosen
    raise ValueError(f"shown step {chosen} does not match step_a={step_a} or step_b={step_b}")


def _atomic_write(path: Path, data: list[dict]) -> None:
    """Write `data` to `path` atomically (unique temp file + os.replace with Windows retry)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp")
    payload = json.dumps(data, indent=2).encode("utf-8")
    try:
        tmp.write_bytes(payload)
        for attempt in range(15):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == 14:
                    raise
                time.sleep(0.02 * (attempt + 1))
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def load(job_dir: str | Path) -> list[dict]:
    """All saved votes for `job_dir`; a missing or unreadable file gives an empty list."""
    try:
        data = json.loads(votes_path(job_dir).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return []
    return [v for v in data if isinstance(v, dict)] if isinstance(data, list) else []


def _load_for_write(job_dir: str | Path) -> list[dict]:
    """The saved votes, read strictly before a write: a missing file is empty; a locked file is retried briefly, then
    the error is raised (the file is never replaced by a one-vote file); a damaged file is kept as
    `votes.json.corrupt-<timestamp>` before the write."""
    path = votes_path(job_dir)
    for attempt in range(15):
        try:
            text = path.read_text(encoding="utf-8-sig")
            break
        except UnicodeDecodeError:
            text = ""  # not UTF-8 text: damaged, moved aside below
            break
        except FileNotFoundError:
            return []
        except PermissionError:
            if attempt == 14:
                raise
            time.sleep(0.02 * (attempt + 1))
    try:
        data = json.loads(text)
    except ValueError:
        data = None
    if not isinstance(data, list):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        target = path.with_name(f"{path.name}.corrupt-{stamp}")
        n = 1
        while target.exists():
            n += 1
            target = path.with_name(f"{path.name}.corrupt-{stamp}-{n}")
        os.replace(path, target)
        return []
    return [v for v in data if isinstance(v, dict)]


def record(job_dir: str | Path, step_a: int, step_b: int, probe_id: str, shown_left: int, shown_right: int,
           choice: str, blind: bool = True) -> dict:
    """Append one vote atomically to `<job>/votes.json` and return the saved record."""
    winner, winner_step = resolve_vote(choice, shown_left, shown_right, step_a, step_b)
    vote = {
        "step_a": int(step_a),
        "step_b": int(step_b),
        "probe_id": str(probe_id),
        "shown_left": int(shown_left),
        "shown_right": int(shown_right),
        "choice": choice,
        "winner": winner,
        "winner_step": winner_step,
        "blind": bool(blind),
        "time": time.time(),
    }
    path = votes_path(job_dir)
    with _write_lock:
        items = _load_for_write(job_dir)
        items.append(vote)
        _atomic_write(path, items)
    return vote


def undo_last(job_dir: str | Path) -> dict | None:
    """Remove and return the most recent vote from `<job>/votes.json`, or None when there are no votes."""
    path = votes_path(job_dir)
    with _write_lock:
        items = _load_for_write(job_dir)
        if not items:
            return None
        removed = items.pop()
        _atomic_write(path, items)
    return removed


def tally(job_dir: str | Path) -> dict[tuple[int, int], dict[str, int]]:
    """Per-checkpoint-pair tally of blind votes: `{(lo, hi): {"a_wins", "b_wins", "ties", "total"}}`, where `a` is
    `lo = min(step_a, step_b)` and `b` is `hi = max(step_a, step_b)`. Only the latest blind vote per `(pair, probe_id)`
    counts."""
    latest: dict[tuple[tuple[int, int], str], dict] = {}
    for v in load(job_dir):
        try:
            if not v.get("blind") or v.get("winner") not in WINNERS:
                continue
            sa, sb = int(v["step_a"]), int(v["step_b"])
            pair = (min(sa, sb), max(sa, sb))
            probe = str(v["probe_id"])
            latest[(pair, probe)] = v
        except (KeyError, TypeError, ValueError):
            continue

    result: dict[tuple[int, int], dict[str, int]] = {}
    for (lo, hi), _probe in latest:
        result.setdefault((lo, hi), {"a_wins": 0, "b_wins": 0, "ties": 0, "total": 0})
    for (pair, _probe), v in latest.items():
        lo, hi = pair
        row = result[pair]
        row["total"] += 1
        winner = v["winner"]
        if winner == "tie":
            row["ties"] += 1
        else:
            w_step = v.get("winner_step")
            if w_step is None:
                w_step = int(v["step_a"]) if winner == "a" else int(v["step_b"])
            if int(w_step) == lo:
                row["a_wins"] += 1
            elif int(w_step) == hi:
                row["b_wins"] += 1
    return result
