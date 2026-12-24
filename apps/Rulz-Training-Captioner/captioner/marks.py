"""Review marks: which captions were checked, and which problems were showing then. No Qt here.

One SQLite file <app folder>/marks.sqlite3, keyed by image path. A mark keeps a fingerprint of the caption it was set
for, never the caption itself, so a changed caption no longer fits it. Nothing is written into dataset folders.

Every call opens the file, runs one short transaction and closes it: nothing holds the file between calls (Windows can
delete it, and a second window can use it). No WAL: it doesn't work on network folders. No call raises for a file that
is busy, damaged, newer or unwritable; `problem` says in plain words what the user should know.
"""
import hashlib
import os
import sqlite3
import threading
import time

from . import config, filelock

FILE, LOCK = "marks.sqlite3", "marks.lock"
VERSION = 1                      # PRAGMA user_version; a later version may add tables (findings, release 6)
KEEP_SECONDS = 365 * 86400       # for prune_before(): a mark is kept a year from when it was last set
TIMEOUT = 0.25                   # seconds SQLite waits for another window before a call gives up (UI thread: short)
BATCH = 500                      # paths per SELECT (old SQLite allows 999 parameters)
TRIES, WAIT = 5, 0.05            # renaming a damaged file another window has open for a moment

_NEWER = "The saved review marks come from a newer version of the app, so they are left as they are."
_MEMORY = " Marks set now are kept only until the app is closed."


class _Newer(Exception):
    pass


def fingerprint(text):
    """What a mark remembers of a caption: a hash of the text as it is saved (model.tidy)."""
    from .model import tidy  # here: model brings Qt with it
    return hashlib.sha256(tidy(text).encode("utf-8", "surrogatepass")).hexdigest()


def _file():
    return os.path.join(config.APP_DIR, FILE)  # read at call time: tests change APP_DIR


def _key(path):
    key = os.path.normcase(os.path.abspath(path))
    return key.encode("utf-8", "backslashreplace").decode("utf-8")  # SQLite refuses a lone surrogate


def _is_busy(error):
    text = str(error).lower()
    return isinstance(error, sqlite3.OperationalError) and ("locked" in text or "busy" in text)


def _is_damaged(error):
    text = str(error).lower()
    return isinstance(error, sqlite3.DatabaseError) and ("malformed" in text or "not a database" in text)


def _connect():
    return sqlite3.connect(_file(), timeout=TIMEOUT, isolation_level=None)  # BEGIN and COMMIT are written out


def _open():
    """A connection to the file, with its table. Raises _Newer, sqlite3.Error or OSError."""
    os.makedirs(config.APP_DIR, exist_ok=True)
    con = _connect()
    try:
        version = con.execute("PRAGMA user_version").fetchone()[0]
        if version > VERSION:
            raise _Newer()
        if version < VERSION:
            con.execute("BEGIN IMMEDIATE")
            if con.execute("PRAGMA user_version").fetchone()[0] < VERSION:  # another window may have been first
                con.execute("CREATE TABLE IF NOT EXISTS marks(path TEXT PRIMARY KEY, fingerprint TEXT NOT NULL,"
                            " codes TEXT NOT NULL, made REAL NOT NULL) WITHOUT ROWID")
                con.execute(f"PRAGMA user_version = {VERSION}")
            con.execute("COMMIT")
    except BaseException:
        con.close()
        raise
    return con


def _still_damaged():
    """Looked at again before the file is moved: another window may have replaced it in the meantime."""
    con = _connect()
    try:
        return con.execute("PRAGMA quick_check").fetchall() != [("ok",)]
    except sqlite3.DatabaseError as e:
        if _is_damaged(e):
            return True
        raise
    finally:
        con.close()


def _move_aside():
    """Rename the file (and a journal left with it) to a new marks.bad-<time> name. Returns that name."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    name, n = f"marks.bad-{stamp}.sqlite3", 1
    while os.path.exists(os.path.join(config.APP_DIR, name)):  # never over an earlier one
        n += 1
        name = f"marks.bad-{stamp}-{n}.sqlite3"
    target = os.path.join(config.APP_DIR, name)
    for attempt in range(TRIES):
        try:
            os.rename(_file(), target)
            break
        except PermissionError:
            if attempt + 1 == TRIES:
                raise
            time.sleep(WAIT)
    if os.path.exists(_file() + "-journal"):  # it belongs to the damaged file, not to the new one
        os.replace(_file() + "-journal", target + "-journal")
    return name


class Marks:
    """The mark store. Safe to use from a writer thread and the UI thread at once.

    problem      None, or a sentence for the user (show it once)
    memory_only  True: the file is not used for the rest of this session
    busy         True: the last call could not reach the file; writes wait in `pending`, reads may be incomplete
    """

    def __init__(self):
        self.problem = None
        self.memory_only = False
        self.busy = False
        self._lock = threading.Lock()
        # key -> (fingerprint, codes, made), or None for a removal: what is not in the file yet. With memory_only
        # this is the whole store.
        self._queue = {}
        self._closed = False

    @property
    def pending(self):
        """How many paths have a change that is not in the file."""
        with self._lock:
            return len(self._queue)

    def get_many(self, paths):
        """{path as given: (fingerprint, frozenset of codes)} of the paths that have a mark."""
        keys = {}
        for p in paths:
            keys.setdefault(_key(p), []).append(p)
        with self._lock:
            if self._closed or not keys:
                return {}
            self._flush()
            found = {}
            wanted = list(keys)

            def read(con):
                con.execute("BEGIN")
                for i in range(0, len(wanted), BATCH):
                    part = wanted[i:i + BATCH]
                    sql = f"SELECT path, fingerprint, codes FROM marks WHERE path IN ({','.join('?' * len(part))})"
                    for key, print_, codes in con.execute(sql, part):
                        if isinstance(print_, str) and isinstance(codes, str):
                            found[key] = (print_, frozenset(filter(None, codes.split(","))))
                con.execute("COMMIT")

            self._run(read)
            for key in keys.keys() & self._queue.keys():  # newer than what the file holds
                mark = self._queue[key]
                if mark is None:
                    found.pop(key, None)
                else:
                    found[key] = mark[:2]
        return {p: mark for key, mark in found.items() for p in keys[key]}

    def set_many(self, marks):
        """Mark [(path, caption text, codes showing)] as checked."""
        now = time.time()
        changes = {_key(p): (fingerprint(text), frozenset(codes), now) for p, text, codes in marks}
        self._change(changes)

    def remove_many(self, paths):
        self._change({_key(p): None for p in paths})

    def flush(self):
        """Try again to write what is waiting. True when nothing is left to write."""
        with self._lock:
            self._flush()
            return not self._queue

    def prune_before(self, when):
        """Forget marks last set before `when` (a time.time() value). Skipped while the file is busy."""
        with self._lock:
            if self._closed:
                return
            self._flush()
            if self.memory_only:
                self._queue = {k: m for k, m in self._queue.items() if m is not None and m[2] >= when}
            else:
                self._run(lambda con: con.execute("DELETE FROM marks WHERE made < ?", (when,)))

    def close(self):
        """Write what is waiting, if the file allows it. Calls after this do nothing."""
        with self._lock:
            if not self._closed:
                self._flush()
                self._closed = True

    # ----------------------------------------------------------------------- with self._lock held
    def _change(self, changes):
        with self._lock:
            if self._closed or not changes:
                return
            self._queue.update(changes)
            self._flush()

    def _flush(self):
        if self._closed or self.memory_only or not self._queue:
            return

        def write(con):
            con.execute("BEGIN IMMEDIATE")
            con.executemany("DELETE FROM marks WHERE path = ?",
                            [(k,) for k, m in self._queue.items() if m is None])
            con.executemany("INSERT OR REPLACE INTO marks(path, fingerprint, codes, made) VALUES (?, ?, ?, ?)",
                            [(k, m[0], ",".join(sorted(m[1])), m[2])
                             for k, m in self._queue.items() if m is not None])
            con.execute("COMMIT")

        if self._run(write):
            self._queue = {}

    def _run(self, work):
        """work(connection) on the file. False when it did not happen: busy, or memory only from now on."""
        if self.memory_only:
            return False
        for attempt in (1, 2):
            try:
                con = _open()
                try:
                    work(con)
                finally:
                    con.close()  # rolls back what was not committed
                self.busy = False
                return True
            except _Newer:
                self._give_up(_NEWER)
            except (sqlite3.Error, OSError) as e:
                if _is_busy(e):
                    self.busy = True
                elif attempt == 1 and _is_damaged(e):
                    if self._set_aside():
                        continue
                else:
                    self._give_up(f"The review marks could not be saved in {_file()} ({e}).")
            return False
        return False

    def _set_aside(self):
        """Move a damaged file away. True: try again. False: busy, or memory only from now on."""
        lock = None
        try:
            lock = filelock.take(os.path.join(config.APP_DIR, LOCK))  # only one window moves the file
            if _still_damaged():
                name = _move_aside()
                self.problem = (f"The file with the saved review marks was damaged. It was set aside as {name} in "
                                f"{config.APP_DIR}, and a new one was started.")
            return True
        except filelock.Held:
            self.busy = True
        except (sqlite3.Error, OSError) as e:
            if _is_busy(e):
                self.busy = True
            else:
                self._give_up(f"The file with the saved review marks is damaged and could not be set aside ({e}).")
        finally:
            filelock.release(lock)
        return False

    def _give_up(self, why):
        self.memory_only = True
        self.busy = False
        self.problem = why + _MEMORY
