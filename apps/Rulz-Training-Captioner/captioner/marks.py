"""Review marks: which captions were checked, and which problems were showing then. Also what the image check found
(2.14.0, vision_check.Finding). No Qt here.

One SQLite file <app folder>/marks.sqlite3, keyed by image path. A mark and a finding keep a fingerprint of the caption
they are for, never the caption itself, so a changed caption no longer fits them. A finding also holds the few words
the check called wrong. Nothing is written into dataset folders.

Every call opens the file, runs one short transaction and closes it: nothing holds the file between calls (Windows can
delete it, and a second window can use it). No WAL: it doesn't work on network folders. No call raises for a file that
is busy, damaged, newer or unwritable; `problem` says in plain words what the user should know.
"""
import hashlib
import os
import sqlite3
import threading
import time

from . import config, filelock, vision_check

FILE, LOCK = "marks.sqlite3", "marks.lock"
VERSION = 2                      # PRAGMA user_version: 1 (2.11.0) has the table marks, 2 (2.14.0) also findings
KEEP_SECONDS = 365 * 86400       # for prune_before(): marks and findings are kept a year from when they were last set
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
    """A connection to the file, with its tables. Raises _Newer, sqlite3.Error or OSError."""
    os.makedirs(config.APP_DIR, exist_ok=True)
    con = _connect()
    try:
        version = con.execute("PRAGMA user_version").fetchone()[0]
        if version > VERSION:
            raise _Newer()
        if version < VERSION:
            con.execute("BEGIN IMMEDIATE")
            version = con.execute("PRAGMA user_version").fetchone()[0]  # another window may have been first
            if version > VERSION:
                raise _Newer()
            if version < VERSION:  # a new file, or one of version 1: its marks stay as they are
                con.execute("CREATE TABLE IF NOT EXISTS marks(path TEXT PRIMARY KEY, fingerprint TEXT NOT NULL,"
                            " codes TEXT NOT NULL, made REAL NOT NULL) WITHOUT ROWID")
                con.execute("CREATE TABLE IF NOT EXISTS findings(path TEXT PRIMARY KEY, fingerprint TEXT NOT NULL,"
                            " finding TEXT NOT NULL, made REAL NOT NULL) WITHOUT ROWID")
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


def _codes(text):
    return frozenset(filter(None, text.split(",")))


class Marks:
    """The store of marks and findings. Safe to use from a writer thread and the UI thread at once.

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
        self._finds = {}  # the same for findings: key -> (fingerprint, Finding, made) or None
        self._closed = False

    @property
    def pending(self):
        """How many paths have a change that is not in the file."""
        with self._lock:
            return len(self._queue.keys() | self._finds.keys())

    def get_many(self, paths):
        """{path as given: (fingerprint, frozenset of codes)} of the paths that have a mark."""
        return self._get(paths, "marks", "codes", _codes, lambda: self._queue)

    def get_findings(self, paths):
        """{path as given: (fingerprint, Finding)} of the paths whose caption was checked against the image. One that
        can't be read is left out: not checked."""
        return self._get(paths, "findings", "finding", vision_check.load, lambda: self._finds)

    def _get(self, paths, table, column, value_of, waiting):
        """The rows of `table` for `paths`, with what is `waiting` to be written over them. `value_of` reads the
        `column`; None means the row is no good."""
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
                    sql = (f"SELECT path, fingerprint, {column} FROM {table} "
                           f"WHERE path IN ({','.join('?' * len(part))})")
                    for key, print_, text in con.execute(sql, part):
                        value = value_of(text) if isinstance(print_, str) and isinstance(text, str) else None
                        if value is not None:
                            found[key] = (print_, value)
                con.execute("COMMIT")

            self._run(read)
            queue = waiting()
            for key in keys.keys() & queue.keys():  # newer than what the file holds
                row = queue[key]
                if row is None:
                    found.pop(key, None)
                else:
                    found[key] = row[:2]
        return {p: row for key, row in found.items() for p in keys[key]}

    def set_many(self, marks):
        """Mark [(path, caption text, codes showing)] as checked."""
        now = time.time()
        self._change({_key(p): (fingerprint(text), frozenset(codes), now) for p, text, codes in marks})

    def remove_many(self, paths):
        """Take the marks off. Findings stay."""
        self._change({_key(p): None for p in paths})

    def set_findings(self, findings):
        """Keep [(path, the caption text that was checked, Finding)], also where nothing was wrong."""
        now = time.time()
        self._change({}, {_key(p): (fingerprint(text), finding, now) for p, text, finding in findings})

    def remove_findings(self, paths):
        self._change({}, {_key(p): None for p in paths})

    def flush(self):
        """Try again to write what is waiting. True when nothing is left to write."""
        with self._lock:
            self._flush()
            return not (self._queue or self._finds)

    def prune_before(self, when):
        """Forget marks and findings last set before `when` (a time.time() value). Skipped while the file is busy."""
        with self._lock:
            if self._closed:
                return
            self._flush()
            if self.memory_only:
                self._queue = {k: m for k, m in self._queue.items() if m is not None and m[2] >= when}
                self._finds = {k: f for k, f in self._finds.items() if f is not None and f[2] >= when}
                return

            def prune(con):
                con.execute("BEGIN IMMEDIATE")
                con.execute("DELETE FROM marks WHERE made < ?", (when,))
                con.execute("DELETE FROM findings WHERE made < ?", (when,))
                con.execute("COMMIT")

            self._run(prune)

    def close(self):
        """Write what is waiting, if the file allows it. Calls after this do nothing."""
        with self._lock:
            if not self._closed:
                self._flush()
                self._closed = True

    # ----------------------------------------------------------------------- with self._lock held
    def _change(self, marks, findings=()):
        with self._lock:
            if self._closed or not (marks or findings):
                return
            self._queue.update(marks)
            self._finds.update(findings)
            self._flush()

    def _flush(self):
        if self._closed or self.memory_only or not (self._queue or self._finds):
            return

        def write(con):
            con.execute("BEGIN IMMEDIATE")
            con.executemany("DELETE FROM marks WHERE path = ?",
                            [(k,) for k, m in self._queue.items() if m is None])
            con.executemany("INSERT OR REPLACE INTO marks(path, fingerprint, codes, made) VALUES (?, ?, ?, ?)",
                            [(k, m[0], ",".join(sorted(m[1])), m[2])
                             for k, m in self._queue.items() if m is not None])
            con.executemany("DELETE FROM findings WHERE path = ?",
                            [(k,) for k, f in self._finds.items() if f is None])
            con.executemany("INSERT OR REPLACE INTO findings(path, fingerprint, finding, made) VALUES (?, ?, ?, ?)",
                            [(k, f[0], vision_check.dump(f[1]), f[2])
                             for k, f in self._finds.items() if f is not None])
            con.execute("COMMIT")

        if self._run(write):
            self._queue, self._finds = {}, {}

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
