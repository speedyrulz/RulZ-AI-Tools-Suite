"""Change the captions of many songs at once, or set one trigger word for a whole dataset, with one undo.

No NiceGUI in here. A plan is made first and writes nothing: the page shows it. `apply` writes it inside the dataset's
lock, and before the first file it saves the old bytes of all of them in `<dataset>/.rulz_prep/.bulk_undo.json`, so
`undo` also works after a crash halfway. A file that changed since the plan is not written over, and one that changed
since `apply` is not put back. Of a JSON file only the trigger word counts: when the rest of it changed since (a BPM that
was saved), `undo` puts the word back and keeps the rest.

The trigger word is the `custom_tag` of each song's `<name>.json`, which every family adds to the caption. The dataset's
own `"trigger"` in `.rulz_dataset.json` lets the page count the songs that do not have it, and says which word an empty
field takes out: it stays as long as a song that was left out still has the word."""
from __future__ import annotations

import base64
import binascii
import dataclasses
import hashlib
import json
import os
import re
from collections.abc import Callable, Collection
from pathlib import Path
from typing import Any

from ..prep.store import STORE_DIR, atomic_write, dataset_lock, json_bytes
from ..runsettings import _read_text, read_sidecars, scan_dataset
from . import dataset, statefile

UNDO_FILE = ".bulk_undo.json"  # a song's record there never starts with a dot
VERSION = 1
OPS = {"replace": "Find and replace", "start": "Add to the start", "end": "Add to the end", "remove": "Remove a phrase"}
UNSAVED = "has unsaved edits on this page: save or revert them first"


@dataclasses.dataclass
class Change:
    file: str  # the sidecar, relative to the dataset (POSIX)
    songs: list[str]  # the songs that read it: song.wav and song.mp3 share theirs
    old: str
    new: str
    before: bytes | None  # None: the file does not exist
    after: bytes


@dataclasses.dataclass
class Plan:
    label: str
    changes: list[Change]
    skipped: list[tuple[str, str]]  # (songs, why)
    trigger: str | None = None  # the dataset's new trigger word ("": none); None: a caption change
    stored: str = ""  # the trigger word it had when the plan was made


@dataclasses.dataclass
class Result:
    done: int  # files written, not counting the dataset's own
    skipped: list[tuple[str, str]]


# ---- the plan ----------------------------------------------------------------------------------------------------

def _word(text: str) -> str:
    """The pattern of `text` where it is not a part of a longer word."""
    return (r"(?<!\w)" if re.match(r"\w", text) else "") + re.escape(text) + (r"(?!\w)" if re.search(r"\w\Z", text) else "")


def _joined(first: str, second: str) -> str:
    """The two texts with a comma between them, or only a space after a sentence."""
    if not first or not second:
        return first or second
    return f"{first}{' ' if first[-1] in '.,;:!?' else ', '}{second}"


def _without(caption: str, phrase: str, flags: int) -> str:
    """`caption` without the phrase, and without the comma or space that would be left over where it stood."""
    gap = r"[ \t]*,?[ \t]*"

    def closed(m: re.Match) -> str:
        before, after = caption[:m.start()], caption[m.end():]
        if not before or before.endswith("\n") or not after or after[0] in "\n.;:!?":
            return ""
        rest = m.group(1) + m.group(2)
        return ", " if "," in rest else " " if rest else ""

    return re.sub(rf"({gap})(?:{_word(phrase)}({gap}))+", closed, caption, flags=flags)


def _editor(op: str, find: str, replace: str, match_case: bool) -> tuple[str, Callable[[str], str]]:
    """What the change is called, and the function that makes a caption's new text."""
    flags = 0 if match_case else re.IGNORECASE
    if op == "replace":
        if not find:
            raise ValueError("Type the text to find.")
        return (f'Replace "{find}" with "{replace}"',
                lambda text: re.sub(re.escape(find), lambda _: replace, text, flags=flags))
    text = find.strip(" \t,")
    if not text:
        raise ValueError("Type the phrase to remove." if op == "remove" else "Type the text to add.")
    if op == "remove":
        return f'Remove "{text}"', lambda caption: _without(caption, text, flags)
    if op not in ("start", "end"):
        raise ValueError(f"unknown bulk edit {op!r}")
    there = re.compile(_word(text) + (r"\Z" if op == "end" else ""), re.IGNORECASE)

    def add(caption: str) -> str:
        if (there.search if op == "end" else there.match)(caption):  # it can be run again after songs were added
            raise ValueError(f"{op}s with it already")
        return _joined(caption, text) if op == "end" else _joined(text, caption)

    return f'Add "{text}" to the {op}', add


def _bytes(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def _caption(audio: Path) -> str:
    """The caption the trainer reads: the caption file's, else the one in the song's JSON."""
    return str(read_sidecars(audio).get("caption") or "")


def _sidecar_key(audio: str | Path) -> str:
    """The same for songs that share their sidecars (on Windows also Song.wav and song.mp3)."""
    return os.path.normcase(Path(audio).with_suffix(""))


def _by_sidecar(root: Path) -> list[list[Path]]:
    """The dataset's songs, those that share their sidecars together."""
    groups: dict[str, list[Path]] = {}
    for audio in scan_dataset(root):
        groups.setdefault(_sidecar_key(audio), []).append(audio)
    return list(groups.values())


def _song_json(path: Path) -> dict[str, Any]:
    """What the song's JSON file holds, {} without one. ValueError when it is damaged."""
    data = json.loads(_read_text(path) or "{}")
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} is not a JSON object")
    return data


def _song_json_bytes(data: dict[str, Any]) -> bytes:
    return json_bytes(data, indent=2) + b"\n"


def _plan(root: Path, label: str, change: Callable[[Path], tuple[Path, str, str, bytes] | None],
          songs: Collection[str] | None, unsaved: Collection[str], trigger: str | None = None) -> Plan:
    """`change(audio)` gives (sidecar, old text, new text, new bytes), or None for a song that stays as it is."""
    plan = Plan(label, [], [], trigger)
    for group in _by_sidecar(root):
        rels = [p.relative_to(root).as_posix() for p in group]
        if songs is not None and not set(songs) & set(rels):
            continue
        names = ", ".join(rels)
        try:
            found = change(group[0])
            if found is None:
                continue
            path, old, new, after = found
            before = _bytes(path)
        except (OSError, ValueError) as e:
            plan.skipped.append((names, str(e)))
            continue
        if set(unsaved) & set(rels):
            plan.skipped.append((names, UNSAVED))
            continue
        plan.changes.append(Change(path.relative_to(root).as_posix(), rels, old, new, before, after))
    return plan


def plan_captions(folder: str | Path, op: str, find: str, replace: str = "", match_case: bool = False, *,
                  songs: Collection[str] | None = None, unsaved: Collection[str] = ()) -> Plan:
    """The caption changes of one of OPS. `songs`: only these (relative POSIX paths), None: all. `unsaved`: songs with
    edits the page has not saved, which are left out."""
    root = Path(folder)
    label, edit = _editor(op, find, replace, match_case)

    def change(audio: Path) -> tuple[Path, str, str, bytes] | None:
        old = _caption(audio)
        text = dataset.normalize_text(old).strip()  # a caption in the JSON may have Windows line endings
        new = dataset.normalize_text(edit(text)).strip()
        if new == text:
            return None
        if not re.search(r"\w", new):  # an empty caption file does not win over a caption in the JSON
            raise ValueError("nothing would be left of the caption")
        return dataset.sidecar_paths(audio)[0], old, new, new.encode("utf-8") + b"\n"

    return _plan(root, label, change, songs, unsaved)


def plan_trigger(folder: str | Path, word: str, *, unsaved: Collection[str] = ()) -> Plan:
    """Give every song this trigger word, in place of a tag it has. An empty word takes the dataset's trigger word out
    again, and leaves a song's own other tag."""
    root = Path(folder)
    word, stored = " ".join(word.split()), dataset.read_trigger(folder)
    if not word and not stored:
        raise ValueError("Type a trigger word. This dataset has none to take out.")

    def change(audio: Path) -> tuple[Path, str, str, bytes] | None:
        path = dataset.meta_path(audio)
        data = _song_json(path)
        old = data.get("custom_tag")
        if old == word or (not word and old != stored):
            return None
        if word:
            data["custom_tag"] = word
        else:
            del data["custom_tag"]
        return path, str(old or ""), word, _song_json_bytes(data)

    label = f'Trigger word "{word}"' if word else f'Take out the trigger word "{stored}"'
    plan = _plan(root, label, change, None, unsaved, trigger=word)
    plan.stored = stored
    return plan


# ---- apply and undo ----------------------------------------------------------------------------------------------

def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _entry(file: str, songs: list[str], before: bytes | None, after: bytes,
           word: tuple[Any, Any] | None = None) -> dict[str, Any]:
    """`word`: the trigger word (before, after) of a JSON file, None for none; a caption file has no `word`."""
    entry = {"file": file, "songs": songs, "after": _hash(after),
             "before": None if before is None else base64.b64encode(before).decode("ascii")}
    return entry if word is None else {**entry, "word": list(word)}


def _has_word(root: Path, word: str) -> bool:
    """Whether a song still has this trigger word."""
    for group in _by_sidecar(root):
        try:
            if _song_json(dataset.meta_path(group[0])).get("custom_tag") == word:
                return True
        except (OSError, ValueError):
            continue
    return False


def _why_not(root: Path, plan: Plan, c: Change, unsaved: Collection[str]) -> str:
    """Why this change is not written now, or an empty text."""
    if set(unsaved) & set(c.songs):
        return UNSAVED
    here = [root / s for s in c.songs if (root / s).is_file()]
    if not here:
        return "the song is gone"
    try:  # the caption also when its file is the same: the one in the JSON may have changed
        same = _bytes(root / c.file) == c.before and (plan.trigger is not None or _caption(here[0]) == c.old)
    except (OSError, ValueError) as e:
        return str(e)
    return "" if same else "changed since the preview"


def apply(folder: str | Path, plan: Plan, unsaved: Collection[str] = ()) -> Result:
    """Write the plan. The old texts are saved first and replace those of the bulk change before it. A song that cannot
    be written is reported and the others go on. The dataset's trigger word is written last, and not when no song was:
    then nothing changes and the bulk change before this one can still be undone."""
    root = Path(folder)
    journal = root / STORE_DIR / UNDO_FILE
    result = Result(0, list(plan.skipped))
    with dataset_lock(root):
        writes: list[tuple[str, bytes]] = []
        entries = []
        if plan.trigger is not None:
            data = dataset.dataset_file_data(root, "try again")  # a damaged file is refused before anything is written
            if dataset.read_trigger(root) != plan.stored:
                raise ValueError("The dataset's trigger word changed since the preview. Press Preview again.")
        for c in plan.changes:
            why = _why_not(root, plan, c, unsaved)
            if why:
                result.skipped.append((", ".join(c.songs), why))
                continue
            writes.append((c.file, c.after))
            word = None if plan.trigger is None else (_song_json(root / c.file).get("custom_tag"), plan.trigger or None)
            entries.append(_entry(c.file, c.songs, c.before, c.after, word))
        if not writes and (plan.trigger is None or plan.changes or plan.skipped):
            return result
        if plan.trigger is not None and plan.trigger != plan.stored:
            old = data.pop("trigger", None)
            if plan.trigger:
                data["trigger"] = plan.trigger
            writes.append((dataset.RIGHTS_FILE, dataset.dataset_file_bytes(data)))
            entries.append(_entry(dataset.RIGHTS_FILE, [], _bytes(root / dataset.RIGHTS_FILE), writes[-1][1],
                                  (old, plan.trigger or None)))
        if not writes:
            return result
        earlier = None
        try:
            _read_undo(root)
            earlier = _bytes(journal)
        except statefile.Damaged:
            statefile.set_aside(journal)
        statefile.write(journal, VERSION, {"label": plan.label, "entries": entries})
        written = 0
        for (file, after), entry in zip(writes, entries):
            if file == dataset.RIGHTS_FILE and (plan.changes and not result.done
                                                or not plan.trigger and _has_word(root, plan.stored)):
                continue
            try:
                atomic_write(root / file, after)
            except OSError as e:
                result.skipped.append((", ".join(entry["songs"]) or file, f"could not be written: {e}"))
                continue
            written += 1
            result.done += bool(entry["songs"])
        if not written:  # nothing to undo here: the bulk change before this one can still be undone
            if earlier is None:
                journal.unlink(missing_ok=True)
            else:
                atomic_write(journal, earlier)
    return result


def _read_undo(root: Path) -> dict[str, Any] | None:
    """The saved undo, checked: a dataset may come from somewhere else, and only its own sidecars are ever written."""
    data = statefile.read(root / STORE_DIR / UNDO_FILE, VERSION)
    if data is None:
        return None
    top = Path(os.path.abspath(root))
    try:
        for e in data["entries"]:
            file = e["file"]
            if not (file == dataset.RIGHTS_FILE or file.endswith((".caption.txt", ".json"))) \
                    or not Path(os.path.abspath(top / file)).is_relative_to(top):
                raise ValueError(f"unexpected file {file}")
            if e["before"] is not None:
                base64.b64decode(e["before"], validate=True)
            if not isinstance(e["after"], str) or not all(isinstance(s, str) for s in e["songs"]) \
                    or ("word" in e and (len(e["word"]) != 2 or not file.endswith(".json"))):
                raise ValueError(f"unexpected entry for {file}")
        str(data["label"])
    except (KeyError, TypeError, AttributeError, ValueError, binascii.Error) as e:
        raise statefile.Damaged(f"the saved undo is damaged: {e}") from e
    return data


def last_change(folder: str | Path) -> dict[str, Any] | None:
    """The bulk change that `undo` takes back: {"label", "songs" (how many)}, None when there is none."""
    data = _read_undo(Path(folder))
    if data is None:
        return None
    return {"label": str(data["label"]), "songs": sum(1 for e in data["entries"] if e["songs"])}


def undo(folder: str | Path, unsaved: Collection[str] = ()) -> Result:
    """Put back exactly what was there before the last bulk change. A song changed since is left alone and named; when
    only something else than the trigger word changed in its JSON, the word is put back and the rest stays. A song that
    could not be put back now (unsaved edits, a locked file) stays in the saved undo, to try again, and the dataset's
    trigger word waits for it."""
    root = Path(folder)
    journal = root / STORE_DIR / UNDO_FILE
    result = Result(0, [])
    with dataset_lock(root):
        data = _read_undo(root)
        if data is None:
            raise ValueError("There is no bulk change to undo.")
        again = []
        for e in data["entries"]:
            path, name = root / e["file"], ", ".join(e["songs"]) or "The dataset's trigger word"
            before = None if e["before"] is None else base64.b64decode(e["before"])
            try:
                now = _bytes(path)
                if now == before:  # never written (a crash halfway), or put back already
                    continue
                if not e["songs"] and e.get("word", [None, None])[1] and again:  # the songs in `again` still have it
                    again.append(e)
                    continue
                if set(unsaved) & set(e["songs"]):
                    result.skipped.append((name, UNSAVED))
                    again.append(e)
                    continue
                if now is not None and _hash(now) == e["after"]:
                    if before is None:
                        path.unlink()
                    else:
                        atomic_write(path, before)
                elif now is None or "word" not in e or not _undo_word(root, e["file"], *e["word"]):
                    result.skipped.append((name, "changed or removed since the bulk change"))
                    continue
            except (OSError, ValueError) as err:
                result.skipped.append((name, f"could not be put back: {err}"))
                again.append(e)
                continue
            result.done += bool(e["songs"])
        if again:
            statefile.write(journal, VERSION, {**data, "entries": again})
        else:
            journal.unlink(missing_ok=True)
    return result


def _undo_word(root: Path, file: str, old: Any, new: Any) -> bool:
    """Put only the trigger word of a JSON file back, and keep what else changed in it. False when the word itself is
    another one now."""
    path, own = root / file, file == dataset.RIGHTS_FILE
    data = dataset.dataset_file_data(root, "try again") if own else _song_json(path)
    key = "trigger" if own else "custom_tag"
    if data.get(key) == old:  # put back already
        return True
    if data.get(key) != new:
        return False
    data.pop(key, None)
    if old is not None:
        data[key] = old
    atomic_write(path, dataset.dataset_file_bytes(data) if own else _song_json_bytes(data))
    return True


def without_trigger(rows: list[dict[str, Any]], trigger: str) -> int:
    """How many songs of the table do not have the dataset's trigger word. Those that share a JSON file count as one, as
    in a plan."""
    return len({_sidecar_key(r["rel"]) for r in rows if r.get("tag") != trigger}) if trigger else 0
