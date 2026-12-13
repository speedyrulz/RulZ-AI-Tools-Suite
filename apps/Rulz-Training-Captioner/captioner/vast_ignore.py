"""The ignored and favorite vast.ai machines, shared by every RulZ app (docs/vast-ignore-contract.md).

A machine is vast.ai's machine_id (a positive integer); offer ids change every listing, the machine stays. Both
lists are in one small JSON file in the suite's config folder; a machine is ignored or a favorite, never both.
No Qt here.
"""
import json
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

APP_ID = "training-captioner"
VERSION = 1
NOTE_MAX = 200
FAVORITE_PRICE_MARGIN = 0.15  # an automatic pick takes a favorite up to 15% above the pick it would make
FILE_NAME = "vast-machines.json"
LOCK_WAIT = 3.0       # seconds to wait for another writer
LOCK_STALE = 30.0     # a lock file older than this is left over from a crash
RETRY = 0.1


class IgnoreError(Exception):
    """The list could not be read or changed; the message says why and nothing was changed."""


def ignore_path():
    env = os.environ.get("RULZ_VAST_MACHINES_FILE", "")
    if env.strip():
        return Path(env)
    if sys.platform == "win32":
        base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        return Path(base) / "RulZ AI Tools Suite" / FILE_NAME
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "rulz-ai-tools-suite" / FILE_NAME


def machine_key(value):
    """The machine id as a positive int, or None (0, missing, negative, bool, float, text that is not digits)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        n = value
    elif isinstance(value, str) and value.isascii() and value.isdigit():
        n = int(value)
    else:
        return None
    return n if n > 0 else None


def _load_doc():
    """(document, error). A missing file is an empty document; anything unreadable is an error."""
    path = ignore_path()
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return {"version": VERSION, "ignored": {}, "favorites": {}}, ""
    except OSError as e:
        return None, str(e)
    try:
        doc = json.loads(raw.decode("utf-8-sig"))
    except (ValueError, UnicodeDecodeError) as e:
        return None, f"not valid JSON ({e})"
    if not isinstance(doc, dict):
        return None, "not a JSON object"
    ver = doc.get("version", VERSION)
    if isinstance(ver, bool) or not isinstance(ver, int):
        return None, "its version is not a number"
    if ver > VERSION:
        return None, f"it was written by a newer version of the apps (version {ver})"
    for k in ("ignored", "favorites"):
        if not isinstance(doc.get(k, {}), dict):
            return None, f"\"{k}\" is not an object"
    return doc, ""


def _clean(m):
    out = {}
    for k, v in (m or {}).items():
        mid = machine_key(k)
        if mid is not None and isinstance(v, dict):
            out[mid] = v
    return out


def read_all():
    """(ignored, favorites, error), each {machine_id: entry}. On an error both are empty for filtering and sorting;
    the caller shows the error once. A machine in both lists counts as ignored. Read fresh at every call."""
    doc, err = _load_doc()
    if doc is None:
        return {}, {}, f"The vast.ai machine list could not be read: {err}"
    ignored = _clean(doc.get("ignored"))
    favorites = {k: v for k, v in _clean(doc.get("favorites")).items() if k not in ignored}
    return ignored, favorites, ""


def read():
    """({ignored machine_id: entry}, error)."""
    ignored, _, err = read_all()
    return ignored, err


def ids():
    return set(read()[0])


def favorite_ids():
    return set(read_all()[1])


def entries():
    """Ignored rows for the Settings list, newest first: (machine_id, entry)."""
    return _newest(read()[0])


def favorite_entries():
    return _newest(read_all()[1])


def _newest(d):
    items = list(d.items())
    items.sort(key=lambda kv: str(kv[1].get("added") or ""), reverse=True)
    return items


# --------------------------------------------------------------------------- writing
def _put_back_live_lock(lock, gone):
    """After a stale takeover rename: True when the renamed file is a live lock (another program replaced the stale
    lock just before our rename); it is put back with an exclusive hard link (fails if a new lock exists already)
    and the caller waits. False when it really was stale. The renamed name is always removed. Without a stat or hard
    links, the renamed file is deleted as before."""
    try:
        live = time.time() - gone.stat().st_mtime <= LOCK_STALE
    except OSError:  # cannot tell: treat it as the stale lock
        live = False
    if live:
        try:
            os.link(gone, lock)
        except FileExistsError:  # a new lock is there already: leave it, wait
            pass
        except (OSError, AttributeError):  # no hard links here: delete it as before
            live = False
    try:
        gone.unlink(missing_ok=True)
    except OSError:
        pass
    return live


def _take_lock(lock):
    """Create the lock exclusively with a random token in it; returns the token. A stale lock is taken over by
    renaming it away (only one program's rename can succeed), never deleted by its own name."""
    token = f"{os.getpid()}-{uuid.uuid4().hex}"
    deadline = time.monotonic() + LOCK_WAIT
    while True:
        try:
            fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            if time.monotonic() >= deadline:  # every retry path, stale takeover included, gives up here
                raise IgnoreError("The vast.ai machine list could not be changed: another program is writing it. "
                                  "Try again in a moment.") from None
            try:
                if time.time() - lock.stat().st_mtime > LOCK_STALE:
                    gone = lock.with_name(f"{lock.name}.stale-{os.getpid()}-{uuid.uuid4().hex[:8]}")
                    try:
                        os.replace(lock, gone)  # fails when another program already took it over
                    except OSError:
                        time.sleep(RETRY)
                        continue
                    if _put_back_live_lock(lock, gone):
                        time.sleep(RETRY)
                    continue
            except OSError:
                pass
            time.sleep(RETRY)
            continue
        except OSError as e:
            raise IgnoreError(f"The vast.ai machine list could not be changed: {e}") from None
        try:
            with os.fdopen(fd, "w", encoding="ascii") as f:
                f.write(token)
        except OSError as e:
            try:
                lock.unlink(missing_ok=True)  # never leave a lock behind that holds no token
            except OSError:
                pass
            raise IgnoreError(f"The vast.ai machine list could not be changed: {e}") from None
        return token


def _release(lock, token):
    """Delete the lock only if it still holds our token (it may have been taken over after going stale)."""
    try:
        if lock.read_text(encoding="ascii") == token:
            lock.unlink(missing_ok=True)
    except (OSError, ValueError):
        pass


def _write(path, doc):
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}-{uuid.uuid4().hex[:8]}")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        for attempt in range(5):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(RETRY)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def _change(fn):
    path = ignore_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise IgnoreError(f"The vast.ai machine list could not be changed: {e}") from None
    lock = path.with_name(path.name + ".lock")
    token = _take_lock(lock)
    try:
        doc, err = _load_doc()
        if doc is None:  # never replace a damaged or newer list with a fresh one
            raise IgnoreError(f"The vast.ai machine list could not be changed because it could not be read: "
                              f"{err}. The file was left as it is.")
        ignored, favorites = doc.get("ignored"), doc.get("favorites")
        ignored = ignored if isinstance(ignored, dict) else {}
        favorites = favorites if isinstance(favorites, dict) else {}
        fn(ignored, favorites)
        doc["ignored"], doc["favorites"] = ignored, favorites
        doc.setdefault("version", VERSION)
        try:
            _write(path, doc)
        except OSError as e:
            raise IgnoreError(f"The vast.ai machine list could not be saved: {e}") from None
    finally:
        _release(lock, token)


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _drop(m, mid):
    for k in [k for k in m if machine_key(k) == mid]:
        del m[k]


def _put(m, mid, note, app, gpu, host_id, dph=None):
    """Add to this list, or only update the note of an entry that is there (added and dph stay)."""
    key = next((k for k in m if machine_key(k) == mid), str(mid))  # keep an odd spelling such as "012"
    cur = m.get(key)
    if isinstance(cur, dict):
        if note:
            cur["note"] = note
        return
    e = {"added": _now(), "note": note, "app": app}
    if gpu:
        e["gpu"] = str(gpu)
    hid = machine_key(host_id)
    if hid is not None:
        e["host_id"] = hid
    if isinstance(dph, (int, float)) and not isinstance(dph, bool) and dph == dph and 0 < dph < float("inf"):
        e["dph"] = round(float(dph), 4)
    m[key] = e


def _prepare(machine_id, note):
    mid = machine_key(machine_id)
    if mid is None:
        raise IgnoreError("This offer does not say which machine it is on, so it can't be marked.")
    note = (note or "").strip()
    if len(note) > NOTE_MAX:
        raise IgnoreError(f"The note is longer than {NOTE_MAX} characters.")
    return mid, note


def add(machine_id, note="", gpu="", host_id=None, app=APP_ID):
    """Ignore this machine (it leaves the favorites)."""
    mid, note = _prepare(machine_id, note)

    def apply(ignored, favorites):
        _drop(favorites, mid)
        _put(ignored, mid, note, app, gpu, host_id)
    _change(apply)


def add_favorite(machine_id, note="", gpu="", host_id=None, dph=None, app=APP_ID):
    """Favorite this machine (it leaves the ignored list). dph is the offer's total $/hour, filled in by the app."""
    mid, note = _prepare(machine_id, note)

    def apply(ignored, favorites):
        _drop(ignored, mid)
        _put(favorites, mid, note, app, gpu, host_id, dph)
    _change(apply)


def remove(machine_id):
    mid = machine_key(machine_id)
    if mid is not None:
        _change(lambda ignored, favorites: _drop(ignored, mid))


def remove_favorite(machine_id):
    mid = machine_key(machine_id)
    if mid is not None:
        _change(lambda ignored, favorites: _drop(favorites, mid))


def split(rows, ignored=None, favorites=None):
    """(kept, hidden) of rows that carry a "machine_id". Each kept row gets a "favorite" flag and favorites come
    first (the order within each group stays). Pass the id sets to use, or they are read from the file."""
    if ignored is None or favorites is None:
        ig, fav, _ = read_all()
        ignored = set(ig) if ignored is None else ignored
        favorites = set(fav) if favorites is None else favorites
    kept, hidden = [], []
    for r in rows:
        mid = machine_key(r.get("machine_id"))
        if mid in ignored:
            hidden.append(r)
        else:
            r["favorite"] = mid is not None and mid in favorites
            kept.append(r)
    kept.sort(key=lambda r: not r["favorite"])  # stable
    return kept, hidden


def pick(rows, key=lambda r: (r["dph"], r["n"])):
    """The offer an automatic pick takes from `rows` (ignored already removed, as search_offers gives them): the
    one picked today (the lowest `key`), unless a favorite costs at most base * (1 + FAVORITE_PRICE_MARGIN), then
    the cheapest such favorite. A base of 0 lets favorites win only at an equal or lower price."""
    if not rows:
        return None
    base = min(rows, key=key)
    limit = (base["dph"] * (1 + FAVORITE_PRICE_MARGIN) if base["dph"] > 0 else base["dph"]) + 1e-9
    favs = [r for r in rows if r.get("favorite") and r["dph"] <= limit]
    return min(favs, key=key) if favs else base
