"""What has to be on this PC before a workflow's machine is deleted (docs/vast-send-contract.md, section 15).

The machine hashes everything below output/ (rulz_agent.py `proof`). Here that list is sorted into what must be here
with the same SHA-256, what is knowingly left on the machine (always named, never skipped in silence) and what this
workflow did not start. Nothing in this module talks to a machine or deletes anything. Standard library only."""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from pathlib import Path

import rulz_remote as remote

_SHA = re.compile(r"[0-9a-f]{64}")
_STATE = re.compile(r"state_(\d+)")
_TEST = re.compile(r"[a-z0-9-]+")

# The programs' own notes in output/ on the machine: none is a result, and several change all the time. Only a name that
# is listed here is left out; any other file has to be on this PC, so a new kind of file stops a delete until it is
# known.
NOTES = {
    "_queue.json": "the queue's own file", "_queue.lock": "the queue's own file", "_queue.tmp": "the queue's own file",
    "_update.json": "the updater's own file", "_update.log": "the updater's own file",
    "_update.lock": "the updater's own file", "_autostop.json": "the setting of AutoStop",
    "_autotests.json": "the list of automatic tests", "_test-start.lock": "a lock",
    "_model_cleanup.lock": "a lock", "_vram_measured.json": "memory measured on that machine",
}
NOTE_FOLDERS = {
    "_watchdog": "the watchdog's own files", "_fetch": "the state of finished downloads",
    "_cachepack": "packed dataset caches, made from your dataset",
    "_history": "the machine's own list of runs, made from the run's files",
    "_crops": "previews its WebUI made", "_regions": "previews its WebUI made", "_face_refs": "previews its WebUI made",
}
HELPER = "remote_render"  # in a run's folder: pictures on their way to and from a render helper (results: samples/)
COMPLETE = "train_state.pt"  # written last: a training state that has it is whole (trainer.save_state)


def note_of(path: str) -> str:
    """Why a file is one of the programs' own notes ("" when it is not)."""
    top, _, rest = path.partition("/")
    if not rest:
        return NOTES.get(top, "")
    if top in NOTE_FOLDERS:
        return NOTE_FOLDERS[top]
    if not top.startswith("_") and rest.startswith(HELPER + "/"):
        return "the exchange folder of the render helper"
    return ""


def _state_of(path: str) -> tuple[str, int] | None:
    """(the folder that holds the states, the step) of a file in a training state below a run's folder."""
    parts = path.split("/")
    for i in range(1, len(parts) - 1):
        found = _STATE.fullmatch(parts[i])
        if found:
            return "/".join(parts[:i]), int(found.group(1))
    return None


def sort_out(listing, jobs, tests=()) -> dict:
    """A `proof` answer, sorted: {"need": [{"path", "size", "sha256"}] (must be here), "older": {(folder, step): [the
    same]} (training states before the newest whole one of their folder), "newest": {folder: step}, "left_out":
    [{"what", "why", "files", "size"}], "foreign": [names this workflow did not start], "problems": [{"path", "why"}]}.
    `jobs` and `tests`: the names of the runs and the ids of the tests the workflow started. Raises ValueError for an
    answer that is not one: nothing is proven then."""
    if not isinstance(listing, dict) or listing.get("v") != 1 or listing.get("complete") is not True \
            or not isinstance(listing.get("files"), list) or not isinstance(listing.get("problems"), list):
        raise ValueError("the machine's file list could not be read")
    if listing.get("output") is not True:
        raise ValueError("there is no output folder on the machine")
    out = {"need": [], "older": {}, "newest": {}, "left_out": [], "foreign": [], "problems": []}
    jobs, tests, seen = set(jobs), set(tests), set()
    notes: dict[tuple, dict] = {}
    kept = []

    def foreign(path):
        top, _, rest = path.partition("/")
        if top == "_tests":  # (a file beside the tests' folders belongs to none of them: it has to be here)
            name, inside, _ = rest.partition("/")
            return f"_tests/{name}" if inside and name not in tests else ""
        return top if rest and not top.startswith("_") and top not in jobs else ""

    def path_of(entry):
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str) or not entry["path"]:
            raise ValueError("the machine's file list could not be read")
        return entry["path"]

    def note(path, why, size):
        what = path.partition("/")[0]
        if what not in NOTES and what not in NOTE_FOLDERS:
            what += "/" + HELPER
        row = notes.setdefault((what, why), {"what": what, "why": why, "files": 0, "size": 0})
        row["files"] += 1
        row["size"] += size
    for entry in listing["problems"]:
        path = path_of(entry)
        why = note_of(path + "/x" if path in NOTE_FOLDERS else path)
        if why:  # (a log that was written to meanwhile: its size is not known, its name is)
            note(path, why, 0)
            continue
        name = foreign(path)
        if name:
            out["foreign"].append(name)
        out["problems"].append({"path": path, "why": str(entry.get("why") or "could not be checked")[:120]})
    for entry in listing["files"]:
        path = path_of(entry)
        size, sha = entry.get("size"), entry.get("sha256")
        if path in seen or not isinstance(size, int) or isinstance(size, bool) or size < 0 \
                or not isinstance(sha, str) or not _SHA.fullmatch(sha):
            raise ValueError("the machine's file list could not be read")
        seen.add(path)
        why = note_of(path)
        if why:
            note(path, why, size)
            continue
        name = foreign(path)
        if name:
            out["foreign"].append(name)
            continue
        if "\\" in path or remote.listing_problem([entry]):
            out["problems"].append({"path": path, "why": "has a name this PC cannot store"})
            continue
        kept.append({"path": path, "size": size, "sha256": sha})
    seen_jobs = {entry["path"].partition("/")[0] for entry in [*kept, *out["problems"]]}
    out["problems"] += [{"path": job, "why": "this run left nothing on the machine"}
                        for job in sorted(jobs - seen_jobs)]
    for entry in kept:
        state = _state_of(entry["path"])
        if state and entry["path"].split("/")[len(state[0].split("/")) + 1:] == [COMPLETE]:
            out["newest"][state[0]] = max(state[1], out["newest"].get(state[0], -1))
    for entry in kept:
        state = _state_of(entry["path"])
        if state and state[1] < out["newest"].get(state[0], -1):
            out["older"].setdefault(state, []).append(entry)
        else:
            out["need"].append(entry)
    out["left_out"] = sorted(notes.values(), key=lambda r: r["what"])
    out["foreign"] = sorted(set(out["foreign"]))
    return out


def mark_of(listing) -> str:
    """One value for the names, sizes and times of a `proof` answer (with or without the hashes), the programs' own
    notes left out: the same value says that nothing came, went or changed. Raises ValueError as sort_out."""
    try:
        if listing["v"] != 1 or listing["complete"] is not True:
            raise ValueError
        rows = [[e["path"], int(e["size"]), int(e["mtime"])] for e in listing["files"] if not note_of(e["path"])]
        odd = [e["path"] for e in listing["problems"] if not note_of(e["path"]) and e["path"] not in NOTE_FOLDERS]
        text = json.dumps([listing["output"], sorted(rows), sorted(odd)])
    except (KeyError, TypeError, ValueError, AttributeError):
        raise ValueError("the machine's file list could not be read") from None
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_here(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _identity(path):
    st = os.lstat(path)
    return (st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev) if stat.S_ISREG(st.st_mode) else None


def why_not(path, size: int, sha256: str, seen: dict | None = None) -> str:
    """"" when the file here has this size and SHA-256, and is the same file after it was read as before. `seen` then
    gets what identifies it, as it was before it was read: still_here() compares with that."""
    try:
        before = _identity(path)
        if before is None:
            return "not on this PC"
        if before[0] != size:
            return "different on this PC"
        digest = sha256_here(path)
        if _identity(path) != before:
            return "changed on this PC while it was read"
    except (FileNotFoundError, NotADirectoryError):
        return "not on this PC"
    except OSError as e:
        return f"cannot be read on this PC ({type(e).__name__})"
    if digest != sha256:
        return "different on this PC"
    if seen is not None:
        seen[str(path)] = before
    return ""


def still_here(seen: dict) -> bool:
    """Whether every file why_not() found good is still the same one, by size, time and identity (nothing is read)."""
    try:
        return all(_identity(path) == was for path, was in seen.items())
    except OSError:
        return False


def not_here(entries, place, seen: dict | None = None) -> list[dict]:
    """The entries that are not on this PC with their size and SHA-256: [{"path", "size", "why"}]. `place(path)` gives
    the file here (None: this PC has no place for it). Every file is read again each time, nothing comes from a cache."""
    out = []
    for e in entries:
        here = place(e["path"])
        why = "no place for it on this PC" if here is None else why_not(here, e["size"], e["sha256"], seen)
        if why:
            out.append({"path": e["path"], "size": e["size"], "why": why})
    return out


def put_in_place(staged, here) -> str:
    """Move a fetched file to its place on this PC. A file that is there already is never overwritten: it stays beside,
    as <name>.pc-copy-<n>, and that name is returned ("" when nothing was there)."""
    staged, here, beside = Path(staged), Path(here), ""
    here.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(here):
        n = 1
        while os.path.lexists(here.with_name(f"{here.name}.pc-copy-{n}")):
            n += 1
        beside = f"{here.name}.pc-copy-{n}"
        os.rename(here, here.with_name(beside))
    try:
        os.rename(staged, here)
    except OSError:
        if beside:  # nothing came in its place: it gets its name back
            os.rename(here.with_name(beside), here)
        raise
    return beside


def verdict(sorted_out: dict, place, seen: dict | None = None) -> dict:
    """{"proven": bool, "missing": [{"path", "size", "why"}], "left_out": [{"what", "why", "files", "size"}],
    "foreign": [names]}. Proven: every needed file is here, everything could be checked and nothing is foreign. Older
    training states are left out, and named, only when the newest whole one of their folder is here; else they are
    needed too. `seen`: see why_not()."""
    missing = [{"path": p["path"], "size": None, "why": p["why"]} for p in sorted_out["problems"]]
    missing += not_here(sorted_out["need"], place, seen)
    left_out = list(sorted_out["left_out"])
    lost = {m["path"] for m in missing}
    for (folder, step), entries in sorted(sorted_out["older"].items()):
        newest = f"{folder}/state_"
        if any(p.startswith(newest) and (_state_of(p) or ("", -1))[1] == sorted_out["newest"][folder] for p in lost):
            missing += not_here(entries, place, seen)
            continue
        what = "/".join(entries[0]["path"].split("/")[:len(folder.split("/")) + 1])
        left_out.append({"what": what, "why": "an older training state; a newer whole one is on this PC",
                         "files": len(entries), "size": sum(e["size"] for e in entries)})
    return {"proven": not missing and not sorted_out["foreign"], "missing": missing, "left_out": left_out,
            "foreign": sorted_out["foreign"]}


def named(missing, foreign=(), most: int = 5) -> str:
    """The missing files and foreign names as one short text for a message."""
    names = [f"{m['path']} ({m['why']})" for m in missing] + [f"{f} (not started by this workflow)" for f in foreign]
    more = len(names) - most
    return "; ".join(names[:most]) + (f"; and {more} more" if more > 0 else "")
