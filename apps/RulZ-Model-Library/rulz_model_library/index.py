"""The SQLite index: one row per model file, a Civitai cache and the scan log.

WAL mode, one connection per thread (the scanner, the hash worker and the UI's handlers all use it). Only rows are
ever deleted here; model files are never touched."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import threading
import time
from collections.abc import Iterator
from pathlib import Path

log = logging.getLogger(__name__)

CONNECT_TIMEOUT = 30.0  # seconds SQLite waits for a lock (connect timeout and busy_timeout)
PROBE_TIMEOUT = 5.0  # the read-only check at open waits at most this long; a locked file is then opened as before
DAMAGE_CODES = (11, 26)  # SQLITE_CORRUPT ("malformed"), SQLITE_NOTADB ("not a database")
DAMAGE_TEXTS = ('file is not a database', 'malformed')  # "database disk image is malformed", "malformed database schema"


def _is_damage(e: BaseException) -> bool:
    """SQLite says the file is damaged (not: locked, cannot be opened, I/O error, read-only). Python 3.11+ carries
    the error code; 3.10 does not, so the message text is the fallback."""
    code = getattr(e, 'sqlite_errorcode', None)
    if isinstance(code, int):
        return (code & 0xFF) in DAMAGE_CODES
    text = str(e).lower()
    return any(t in text for t in DAMAGE_TEXTS)


class _Damaged(Exception):
    pass


class IndexMoveError(OSError):
    """The index could not be moved aside, and the renames already done were undone: nothing was changed."""


class IndexMoveIncomplete(IndexMoveError):
    """Files of the index were moved and could not all be put back: the message says which file is where. Nothing was
    deleted, but the index is not as it was, so the app does not go on (never caught to open the index's name)."""


class IndexDamaged(Exception):
    """The index is damaged and repair was off (Index(path, repair=False)): nothing was changed."""

SCHEMA = """
CREATE TABLE IF NOT EXISTS files (
    key TEXT PRIMARY KEY, side TEXT, path TEXT, name TEXT, folder TEXT, root_id TEXT, root_label TEXT, rel TEXT,
    size INTEGER, mtime REAL, format TEXT, kind TEXT, base_model TEXT, meta TEXT, tensors INTEGER,
    header_ok INTEGER, error TEXT, is_link INTEGER, real_path TEXT, sig TEXT,
    sha256 TEXT, hash_state TEXT, hash_error TEXT, sha_size INTEGER, sha_mtime REAL,
    hf TEXT, run TEXT, seen_scan INTEGER
);
CREATE INDEX IF NOT EXISTS files_root ON files(root_id);
CREATE INDEX IF NOT EXISTS files_sha ON files(sha256);
CREATE INDEX IF NOT EXISTS files_real ON files(side, real_path);
CREATE TABLE IF NOT EXISTS civitai (sha256 TEXT PRIMARY KEY, json TEXT, checked_at REAL);
CREATE TABLE IF NOT EXISTS scans (id INTEGER PRIMARY KEY AUTOINCREMENT, started REAL, finished REAL, roots_json TEXT);
CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT);
"""
# 0.3.0: a table added after 0.2.2. An index opened with repair=False (the settings-problem state) is not migrated:
# it gets only SCHEMA_BASE, and the pickle methods treat the missing table as "nothing cached" and write nothing.
SCHEMA_PICKLE = """
CREATE TABLE IF NOT EXISTS pickle_scans (key TEXT PRIMARY KEY, size INTEGER, mtime REAL, verdict TEXT, json TEXT,
    checked_at REAL);
"""
# 0.6.0: the disk health re-check results, added the same way (not in the settings-problem state).
SCHEMA_VERIFY = """
CREATE TABLE IF NOT EXISTS verify (side TEXT, real_path TEXT, checked_at REAL, size INTEGER, mtime REAL,
    expected TEXT, found TEXT, state TEXT, error TEXT, PRIMARY KEY (side, real_path));
"""
# 0.7.0: what the ComfyUI workflow files name (refs is JSON), added the same way (not in the settings-problem state).
SCHEMA_WORKFLOWS = """
CREATE TABLE IF NOT EXISTS workflows (side TEXT, path TEXT, folder_id TEXT, name TEXT, size INTEGER, mtime REAL,
    kind TEXT, refs TEXT, error TEXT, seen INTEGER, PRIMARY KEY (side, path));
CREATE TABLE IF NOT EXISTS workflow_scanned (folder_id TEXT PRIMARY KEY, side TEXT);
"""
# 0.8.0: what Civitai said about the versions of a model (json), added the same way (not in the settings-problem state).
SCHEMA_UPDATES = """
CREATE TABLE IF NOT EXISTS civitai_updates (model_id INTEGER PRIMARY KEY, json TEXT, checked_at REAL);
"""
SCHEMA_BASE = SCHEMA
SCHEMA = SCHEMA_BASE + SCHEMA_PICKLE + SCHEMA_VERIFY + SCHEMA_WORKFLOWS + SCHEMA_UPDATES

JSON_COLUMNS = ('meta', 'hf', 'run')
BOOL_COLUMNS = ('header_ok', 'is_link')
LIGHT_COLUMNS = ('key', 'side', 'path', 'name', 'root_id', 'size', 'mtime', 'header_ok', 'error', 'is_link', 'real_path',
                 'sha256', 'hash_state', 'sha_size', 'sha_mtime', 'run')
_UNREAD = object()
LINK_LOST = 'the link points to a file that was renamed, moved or deleted'  # see Index.links_lost
MTIME_TOLERANCE = 0.002
ROOT_READ = 'root_read:'  # meta keys: the source (side and path) whose last scan saw the whole folder
HASH_MTIME_TOLERANCE = 1e-3
USE_RETURNING = sqlite3.sqlite_version_info >= (3, 35, 0)  # UPDATE ... RETURNING


def _parsed_key(raw):
    """The key of a stored JSON text in Index._parsed: its digest, so the text itself is not held a second time. A BLOB
    (a foreign database) has a key of its own; any other type stays itself (json.loads refuses it)."""
    if isinstance(raw, str):
        return hashlib.sha256(raw.encode('utf-8', 'surrogatepass')).digest()
    if isinstance(raw, bytes):
        return 'blob', hashlib.sha256(raw).digest()
    return raw


def _share_strings(meta: dict, share: dict) -> dict:
    """meta with its keys and short text values taken from `share`: most files of a library repeat the same ones. Not
    sys.intern: Python 3.12 never frees an interned string."""
    return {share.setdefault(k, k): share.setdefault(v, v) if type(v) is str and len(v) <= 16 else v
            for k, v in meta.items()}


def same_stat(size_a, mtime_a, size_b, mtime_b) -> bool:
    if size_a is None or size_b is None or mtime_a is None or mtime_b is None:
        return False
    return int(size_a) == int(size_b) and abs(float(mtime_a) - float(mtime_b)) < MTIME_TOLERANCE


class Index:
    def __init__(self, path, repair: bool = True, rebuild: bool = False) -> None:
        """repair=False: a damaged file is never moved or rebuilt; IndexDamaged is raised and nothing on disk is
        changed (the read-only check leaves -wal and -shm as they are).

        rebuild=True (with repair; the user asked for a clean index, acted on at a start before anything else uses
        the index): the existing index is moved aside as index.sqlite.before-rebuild-<time> and a new, empty one is
        made. A damaged file is handled by the damaged-index path instead (not twice). When the move, or making the
        new index, fails, the old index is opened as usual and `rebuild_failed` says why."""
        self._repair = repair
        self._rebuild_asked = bool(rebuild) and repair
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._conns: list[sqlite3.Connection] = []
        self._lock = threading.Lock()
        self._revision = 0
        self._closed = False
        self._parsed: dict = {}  # all_files(): digest of a JSON text -> its value, of the latest call
        self._answers: dict = {}  # civitai_map(): sha256 -> ((digest of the JSON text, checked_at), its value)
        self.rebuilt: dict | None = None  # set when a damaged index was moved aside and a new one made
        self.replaced: dict | None = None  # set when a rebuild the user asked for was done at this open
        self.rebuild_failed = ''  # why a rebuild the user asked for was not done ('' = it was, or none was asked)
        self._open()

    # ---- opening, and a damaged file

    def _open(self) -> None:
        """Open, check and set up the schema. A damaged file (SQLite's "not a database" or "malformed", or a
        quick_check answer other than ok) is checked again on a fresh connection (this PC has had unreliable reads);
        damaged twice, it is moved aside with its -wal and -shm (never deleted) and a new index is made. Any other
        error (locked, cannot be opened, I/O, read-only) is raised as it is.

        The check runs first on a read-only connection: closing a read-write connection to a damaged file makes
        SQLite delete its -wal and -shm, which are to be kept with it."""
        existed = os.path.lexists(self.path)
        state, reason = self._probe()
        unchecked = reason
        if state == 'damaged':
            state, again = self._probe()  # a fresh connection: is it really damaged?
            if state == 'damaged':
                self._rebuild(again)
                return
            if state == 'ok':
                log.warning('the index check failed once (%s) and passed on a second read: using the index', reason)
            else:
                unchecked = 'it looked damaged once (%s), then the check could not run (%s)' % (reason, again)
                if self._repair:
                    log.warning('the index check failed once (%s); the second check could not run (%s): the '
                                'read-write open checks it again', reason, again)
        if not self._repair and existed and state != 'ok':
            # Not verified: a read-write open of a damaged file would let SQLite delete its -wal and -shm on close.
            raise IndexDamaged('The library index %s could not be checked (%s); it was left as it is.'
                               % (self.path, unchecked or 'no answer'))
        if self._rebuild_asked and existed and self._rebuild_on_purpose():
            return  # a new, empty index is in place
        try:
            self._open_checked(check=state != 'ok')
            return
        except _Damaged as first:
            self._drop_conns()
            reason = str(first)
        try:
            self._open_checked(check=True)
            log.warning('the index check failed once (%s) and passed on a second read: using the index', reason)
            return
        except _Damaged as second:
            self._drop_conns()
            reason = str(second)
        self._rebuild(reason)

    def _rebuild(self, reason: str) -> None:
        if not self._repair:  # nothing on disk is changed: the caller decides what to do instead
            self._drop_conns()
            raise IndexDamaged('The library index %s looks damaged (%s); it was left as it is.' % (self.path, reason))
        kept = self._move_aside()
        log.warning('the index was damaged (%s): kept as %s, a new index is made', reason, kept)
        self._conn().executescript(SCHEMA)
        self.rebuilt = {'reason': reason, 'kept': str(kept), 'at': time.time()}
        # A rebuild asked for at this start that could not move the file (it was then found damaged here) is not a
        # "nothing was changed": the damaged-index notice says what happened.
        self.rebuild_failed = ''

    def _rebuild_on_purpose(self) -> bool:
        """(At open, before anything uses the index.) The user asked for a clean index: index.sqlite and its -wal /
        -shm are moved aside as index.sqlite.before-rebuild-<time> (never overwritten, never deleted) and a new,
        empty index is made. True when the new index is in place. False when nothing was changed: the move failed
        and was undone, or the new index could not be made and the old files were put back; `rebuild_failed` says
        why, and the old index is then opened as usual. IndexMoveIncomplete (the app does not start) when files were
        moved and could not all be put back: opening the index's name then would make a new index next to the old
        one's -wal."""
        self._drop_conns()  # none are open yet; Windows cannot rename an open file
        try:
            kept = self._move_aside('before-rebuild')
        except IndexMoveIncomplete:
            log.error('the index could not be rebuilt as asked, and its files could not all be put back')
            raise
        except IndexMoveError as e:
            self.rebuild_failed = str(e.__cause__ or e)
            log.warning('the index could not be rebuilt as asked: it could not be moved aside (%s); the old index '
                        'is used', self.rebuild_failed)
            return False
        try:
            self._open_checked(check=False)
        except Exception as e:
            self._drop_conns()
            reason = str(e) or type(e).__name__
            try:
                self._put_back(kept)
            except OSError as back:
                log.exception('the old index could not be put back from %s', kept)
                raise IndexMoveIncomplete('A new library index could not be made (%s), and the old index could not '
                                          'be put back: it is kept as %s. Close any program that uses these files and '
                                          'start the app again.' % (reason, kept)) from back
            self.rebuild_failed = 'the new index could not be made (%s)' % reason
            log.warning('the index could not be rebuilt as asked: %s; the old index was put back and is used',
                        self.rebuild_failed)
            return False
        self.replaced = {'kept': str(kept), 'at': time.time()}
        log.warning('the index was rebuilt as asked: the old one is kept as %s, a new index is made', kept)
        return True

    def _put_back(self, kept: Path) -> None:
        """After a new index could not be made: whatever it left on the index's names is moved aside first (label
        'failed-rebuild'; never deleted), then the old files go back to their names. Every rename goes onto a name
        that does not exist (never overwritten); a failed one undoes the ones before it and raises OSError."""
        left = [s for s in ('', '-wal', '-shm') if os.path.lexists(str(self.path) + s)]
        if left:
            aside = self._free_base('failed-rebuild')
            self._rename_all([(Path(str(self.path) + s), Path(str(aside) + s)) for s in left])
        self._rename_all([(Path(str(kept) + s), Path(str(self.path) + s)) for s in ('', '-wal', '-shm')
                          if os.path.lexists(str(kept) + s)])

    @staticmethod
    def _rename_all(moves: list[tuple[Path, Path]]) -> None:
        done: list[tuple[Path, Path]] = []
        for src, dst in moves:
            try:
                if os.path.lexists(dst):
                    raise FileExistsError(17, 'the name is taken', str(dst))
                os.replace(src, dst)
            except OSError:
                for d_src, d_dst in reversed(done):
                    try:
                        if not os.path.lexists(d_src):
                            os.replace(d_dst, d_src)
                    except OSError:
                        log.exception('could not put %s back as %s', d_dst, d_src)
                raise
            done.append((src, dst))

    @staticmethod
    def _quick_check(conn: sqlite3.Connection) -> list[str]:
        return [str(r[0]) for r in conn.execute('PRAGMA quick_check').fetchall()]

    def _probe(self) -> tuple[str, str]:
        """quick_check on a read-only connection: ('ok', ''), ('damaged', reason), or ('unknown', error) when the
        file is not there or the check could not run for another reason (the read-write open then checks)."""
        if not self.path.is_file():
            return 'unknown', ''
        try:
            conn = sqlite3.connect(self.path.resolve().as_uri() + '?mode=ro', uri=True,
                                   timeout=min(CONNECT_TIMEOUT, PROBE_TIMEOUT), check_same_thread=False)
        except sqlite3.Error as e:
            return ('damaged' if _is_damage(e) else 'unknown'), str(e)
        try:
            answer = self._quick_check(conn)
        except sqlite3.Error as e:
            return ('damaged' if _is_damage(e) else 'unknown'), str(e)
        finally:
            conn.close()
        if answer != ['ok']:
            return 'damaged', 'quick_check: %s' % '; '.join(answer[:5])
        return 'ok', ''

    def _open_checked(self, check: bool = True) -> None:
        """Raises _Damaged for damage, anything else as it comes."""
        try:
            conn = self._conn()
            if check:
                answer = self._quick_check(conn)
                if answer != ['ok']:
                    raise _Damaged('quick_check: %s' % '; '.join(answer[:5]))
            conn.executescript(SCHEMA if self._repair else SCHEMA_BASE)
        except sqlite3.DatabaseError as e:
            if _is_damage(e):
                raise _Damaged(str(e)) from e
            self._drop_conns()
            raise
        except _Damaged:
            raise
        except BaseException:
            self._drop_conns()
            raise

    def _drop_conns(self) -> None:
        """Close every connection (Windows cannot rename an open file) and forget them."""
        with self._lock:
            conns, self._conns = self._conns, []
        for c in conns:
            try:
                c.close()
            except sqlite3.Error:
                pass
        self._local = threading.local()

    def _free_base(self, label: str) -> Path:
        """index.sqlite.<label>-<time>, with -2, -3 ... after the time when that name (or its -wal / -shm) is taken."""
        stamp = time.strftime('%Y%m%d-%H%M%S')
        base = self.path.with_name('%s.%s-%s' % (self.path.name, label, stamp))
        n = 2
        while any(os.path.lexists(str(base) + s) for s in ('', '-wal', '-shm')):
            base = self.path.with_name('%s.%s-%s-%d' % (self.path.name, label, stamp, n))
            n += 1
        return base

    def _move_aside(self, label: str = 'broken') -> Path:
        """index.sqlite -> index.sqlite.<label>-<time>, and its -wal / -shm to ...<label>-<time>-wal / -shm (label:
        'broken' for a damaged file, 'before-rebuild' for one the user asked to replace). A name that is taken is
        never overwritten. If a rename fails, the ones already done are undone and IndexMoveError is raised
        ("nothing was changed"). When an undo fails too, IndexMoveIncomplete says which file is where instead."""
        base = self._free_base(label)
        moves = [(self.path, base)]
        for s in ('-wal', '-shm'):
            src = Path(str(self.path) + s)
            if os.path.lexists(src):
                moves.append((src, Path(str(base) + s)))
        done: list[tuple[Path, Path]] = []
        for src, dst in moves:
            try:
                os.rename(src, dst)
            except OSError as e:
                not_back: list[tuple[Path, Path]] = []
                for d_src, d_dst in reversed(done):
                    try:
                        os.rename(d_dst, d_src)
                    except OSError:
                        log.exception('could not put %s back as %s', d_dst, d_src)
                        not_back.append((d_src, d_dst))
                what = 'is damaged and ' if label == 'broken' else ''
                if not not_back:
                    raise IndexMoveError('The library index %s %scould not be moved aside (%s). Nothing was changed. '
                                         'Close any program that uses it and start the app again.'
                                         % (self.path, what, e)) from e
                moved = {s for s, _d in not_back}
                where = '; '.join('%s could not be put back: it is now %s' % (s.name, d.name)
                                  for s, d in reversed(not_back))
                own = [s.name for s, _d in moves if s not in moved]
                raise IndexMoveIncomplete(
                    'The library index %s %scould not be moved aside (%s), and the move could not be undone. %s.%s '
                    'Nothing was deleted. Close any program that uses these files, give them back their names by '
                    'hand, and start the app again.'
                    % (self.path, what, e, where,
                       (' These keep their own names: %s.' % ', '.join(own)) if own else '')) from e
            done.append((src, dst))
        return base

    # ---- plumbing

    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, 'conn', None)
        if conn is None:
            if self._closed:
                raise RuntimeError('the index is closed')
            conn = sqlite3.connect(str(self.path), timeout=CONNECT_TIMEOUT, check_same_thread=False)
            try:
                conn.row_factory = sqlite3.Row
                conn.execute('PRAGMA journal_mode=WAL')
                conn.execute('PRAGMA synchronous=NORMAL')
                conn.execute('PRAGMA busy_timeout=%d' % int(CONNECT_TIMEOUT * 1000))
            except BaseException:
                conn.close()  # never leave a half-set-up connection open (it would hold the file)
                raise
            self._local.conn = conn
            with self._lock:
                self._conns.append(conn)
        return conn

    def release_thread(self) -> None:
        """Close the calling thread's connection, if it has one. A background thread calls this when its work ends
        (a scan, a file action, a hash run, a Civitai run, the startup): without it every new thread would leave a
        connection open until close(). Safe to call twice or after close(); the thread may use the index again
        (a new connection is made then)."""
        conn = getattr(self._local, 'conn', None)
        if conn is None:
            return
        self._local.conn = None
        with self._lock:
            try:
                self._conns.remove(conn)
            except ValueError:
                pass
        try:
            conn.close()
        except sqlite3.Error:
            pass

    @property
    def revision(self) -> int:
        """Bumped by every write, so callers can cache what they derived from the rows."""
        return self._revision

    def _bump(self) -> None:
        with self._lock:
            self._revision += 1

    def close(self) -> None:
        self._closed = True
        self._drop_conns()

    @staticmethod
    def _row(row: sqlite3.Row) -> dict:
        d = dict(row)
        for c in JSON_COLUMNS:
            raw = d.get(c)
            try:
                d[c] = json.loads(raw) if raw else None
            except ValueError:
                d[c] = None
        if d.get('meta') is None:
            d['meta'] = {}
        for c in BOOL_COLUMNS:
            d[c] = bool(d.get(c))
        return d

    # Every write is `with conn:` or rolls back by hand: a write that gave up on a lock would else leave its transaction
    # open, and that thread would read old rows and fail to write until the app is restarted.

    # ---- scans

    def begin_scan(self, roots: list[str] | None = None) -> int:
        conn = self._conn()
        with conn:
            cur = conn.execute('INSERT INTO scans(started, roots_json) VALUES (?, ?)',
                               (time.time(), json.dumps(roots or [])))
        return int(cur.lastrowid)

    def finish_scan(self, scan_id: int) -> None:
        conn = self._conn()
        with conn:
            conn.execute('UPDATE scans SET finished=? WHERE id=?', (time.time(), scan_id))

    def last_finished(self) -> float | None:
        row = self._conn().execute('SELECT MAX(finished) AS f FROM scans').fetchone()
        return row['f'] if row and row['f'] else None

    def upsert_file(self, rec: dict, scan_id: int, commit: bool = True) -> bool:
        """Insert or update a scanned file. A changed size or mtime makes an existing hash 'stale'. False when the row
        already held exactly this: then only seen_scan is written and the revision stays (nothing a caller could have
        derived from the rows changed). commit=False: the caller commits, and bumps the revision after that."""
        conn = self._conn()
        old = conn.execute('SELECT * FROM files WHERE key=?', (rec['key'],)).fetchone()
        sha = state = herr = sha_size = sha_mtime = run = None
        state = 'none'
        if old is not None:
            sha, state, herr = old['sha256'], old['hash_state'] or 'none', old['hash_error']
            sha_size, sha_mtime, run = old['sha_size'], old['sha_mtime'], old['run']
            if sha and not same_stat(rec['size'], rec['mtime'], sha_size, sha_mtime):
                state = 'stale'
            elif not sha and state in ('error', 'stale'):
                state = 'none'
            if sha and state == 'stale' and same_stat(rec['size'], rec['mtime'], sha_size, sha_mtime):
                state = 'done'
        else:
            # a new row (a link, or a second path) for a file another row already holds a finished hash for
            same = conn.execute(
                "SELECT sha256, sha_size, sha_mtime FROM files WHERE side=? AND real_path=? AND key<>? "
                "AND hash_state='done' AND sha256 IS NOT NULL AND sha256<>''",
                (rec['side'], rec.get('real_path') or rec['path'], rec['key'])).fetchall()
            for o in same:
                if same_stat(rec['size'], rec['mtime'], o['sha_size'], o['sha_mtime']):
                    sha, sha_size, sha_mtime, state = o['sha256'], o['sha_size'], o['sha_mtime'], 'done'
                    break
        values = {
            'key': rec['key'], 'side': rec['side'], 'path': rec['path'], 'name': rec['name'],
            'folder': rec['folder'], 'root_id': rec['root_id'], 'root_label': rec['root_label'], 'rel': rec['rel'],
            'size': rec['size'], 'mtime': rec['mtime'], 'format': rec['format'], 'kind': rec['kind'],
            'base_model': rec.get('base_model') or '', 'meta': json.dumps(rec.get('meta') or {}),
            'tensors': rec.get('tensors'), 'header_ok': 1 if rec.get('header_ok', True) else 0,
            'error': rec.get('error') or '', 'is_link': 1 if rec.get('is_link') else 0,
            'real_path': rec.get('real_path') or rec['path'], 'sig': rec.get('sig'),
            'hf': json.dumps(rec['hf']) if rec.get('hf') else None,
            'sha256': sha, 'hash_state': state, 'hash_error': herr, 'sha_size': sha_size, 'sha_mtime': sha_mtime,
            'run': run, 'seen_scan': scan_id,
        }
        changed = old is None or any(old[c] != v for c, v in values.items() if c != 'seen_scan')
        if changed:
            cols = ', '.join(values)
            marks = ', '.join('?' for _ in values)
            conn.execute('INSERT OR REPLACE INTO files(%s) VALUES (%s)' % (cols, marks), list(values.values()))
        else:  # finish_root drops the rows the scan did not see, so this is always written
            conn.execute('UPDATE files SET seen_scan=? WHERE key=?', (scan_id, rec['key']))
        if commit:
            conn.commit()
            if changed:
                self._bump()
        return changed

    def upsert_files(self, recs: list[dict], scan_id: int) -> None:
        """Write a batch of scanned files in one short transaction (the write lock is taken first, so the old hash
        each row carries over is read under it). Nothing is left open: all rows are written or none."""
        if not recs:
            return
        conn = self._conn()
        if conn.in_transaction:
            conn.commit()
        conn.execute('BEGIN IMMEDIATE')
        changed = False
        try:
            for rec in recs:
                changed = self.upsert_file(rec, scan_id, commit=False) or changed
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        if changed:
            self._bump()

    def commit(self) -> None:
        self._conn().commit()
        self._bump()

    @staticmethod
    def _but(keep) -> tuple:
        """(SQL, values) that leaves these keys out of a DELETE."""
        keep = list(keep)
        return (' AND key NOT IN (%s)' % ', '.join('?' * len(keep)) if keep else ''), tuple(keep)

    def finish_root(self, root_id: str, scan_id: int, keep=()) -> int:
        """After a complete scan of a root: drop the rows of that root that scan did not see (rows only). keep (0.17.0):
        keys that stay in any case (the files of an open repair)."""
        conn = self._conn()
        but, values = self._but(keep)
        with conn:
            cur = conn.execute('DELETE FROM files WHERE root_id=? AND seen_scan IS NOT ?' + but,
                               (root_id, scan_id) + values)
        if cur.rowcount:
            self._bump()
        return cur.rowcount

    def delete_side(self, side: str, keep=()) -> int:
        """Drop every row of one side (rows only; files are never touched). keep: see finish_root."""
        conn = self._conn()
        but, values = self._but(keep)
        with conn:
            cur = conn.execute('DELETE FROM files WHERE side=?' + but, (side,) + values)
            conn.execute('DELETE FROM meta WHERE k LIKE ? AND v LIKE ?', (ROOT_READ + '%', '["%s",%%' % side))
        self._bump()
        return cur.rowcount

    def count_side(self, side: str) -> int:
        return int(self._conn().execute('SELECT COUNT(*) AS n FROM files WHERE side=?', (side,)).fetchone()['n'])

    def get_meta(self, key: str) -> str | None:
        row = self._conn().execute('SELECT v FROM meta WHERE k=?', (key,)).fetchone()
        return row['v'] if row else None

    def set_meta(self, key: str, value: str) -> None:
        conn = self._conn()
        with conn:
            conn.execute('INSERT OR REPLACE INTO meta(k, v) VALUES (?, ?)', (key, value))

    def delete_root(self, root_id: str, keep=()) -> int:
        """Drop every row of one root (rows only). keep: see finish_root."""
        conn = self._conn()
        but, values = self._but(keep)
        with conn:
            cur = conn.execute('DELETE FROM files WHERE root_id=?' + but, (root_id,) + values)
            conn.execute('DELETE FROM meta WHERE k=?', (ROOT_READ + root_id,))
        self._bump()
        return cur.rowcount

    # ---- which sources were read completely (0.14.0)

    def set_root_read(self, root_id: str, side: str, path: str, read: bool) -> None:
        """Record that the last scan of a source saw its whole folder, or (read=False) that it did not."""
        self.set_meta(ROOT_READ + root_id, json.dumps([side, path]) if read else '')

    def root_read(self, root_id: str, side: str, path: str) -> bool:
        """Was this folder (not another one that had the id before) read completely by its last scan?"""
        return self.get_meta(ROOT_READ + root_id) == json.dumps([side, path])

    def mark_old_roots(self, roots) -> None:
        """Once per index: an index of an older version has no marks, so a source that a finished scan listed counts as
        read (the scan log does not say whether that scan saw all of it)."""
        if self.get_meta('root_marks'):
            return
        listed: set = set()
        for row in self._conn().execute('SELECT roots_json FROM scans WHERE finished IS NOT NULL').fetchall():
            try:
                listed.update(json.loads(row['roots_json'] or '[]'))
            except (ValueError, TypeError):
                continue
        for r in roots:
            if r.id in listed:
                self.set_root_read(r.id, r.side, r.path, True)
        self.set_meta('root_marks', '1')

    # ---- rows after a file action (rows only; the action itself changed the file)

    MOVABLE = ('key', 'side', 'path', 'name', 'folder', 'root_id', 'root_label', 'rel', 'real_path', 'is_link',
               'size', 'mtime', 'sha256', 'hash_state', 'hash_error', 'sha_size', 'sha_mtime')

    def move_row(self, old_key: str, new_fields: dict, keep_old: bool = False, carry_verify: bool = True) -> None:
        """Store the row of old_key under new_fields['key'] with those fields changed; everything else (header
        data, hash, run) is carried over. keep_old: add the new row and keep the old one (a copy whose original
        could not be moved to the holding folder). carry_verify: the disk re-check's result goes along (the same file
        under another name); False for a copy, whose bytes were just checked. Raises KeyError when old_key has no
        row."""
        bad = [k for k in new_fields if k not in self.MOVABLE]
        if bad or 'key' not in new_fields:
            raise ValueError('move_row: bad fields %s' % bad)
        conn = self._conn()
        try:
            row = conn.execute('SELECT * FROM files WHERE key=?', (old_key,)).fetchone()
            if row is None:
                raise KeyError(old_key)
            d = dict(row)
            for k, v in new_fields.items():
                d[k] = (1 if v else 0) if k == 'is_link' else v
            if not keep_old:
                conn.execute('DELETE FROM files WHERE key=?', (old_key,))
            cols = ', '.join(d)
            conn.execute('INSERT OR REPLACE INTO files(%s) VALUES (%s)' % (cols, ', '.join('?' for _ in d)),
                         list(d.values()))
            old_real, new_real = (row['side'], row['real_path']), (d['side'], d['real_path'])
            if old_real != new_real:
                self._move_verify(conn, old_real, new_real, d, carry_verify and not keep_old)
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        self._bump()

    def _move_verify(self, conn: sqlite3.Connection, old: tuple, new: tuple, d: dict, carry: bool) -> None:
        """(Inside move_row's transaction.) The re-check result is kept per real path: without this, renaming a file
        found changed on disk would make it look healthy, and Keep one copy could keep it over the good copy."""
        if not self._repair:
            return
        try:
            v = conn.execute('SELECT * FROM verify WHERE side=? AND real_path=?', old).fetchone()
            conn.execute('DELETE FROM verify WHERE side=? AND real_path=?', new)  # about a file that is gone
            if v is None:
                return
            if carry and v['expected'] == d['sha256'] and same_stat(v['size'], v['mtime'], d['size'], d['mtime']):
                nv = dict(v, side=new[0], real_path=new[1], size=d['size'], mtime=d['mtime'])
                conn.execute('INSERT OR REPLACE INTO verify(%s) VALUES (%s)' % (', '.join(nv), ', '.join(
                    '?' for _ in nv)), list(nv.values()))
            if not self._count_real(conn, *old):
                conn.execute('DELETE FROM verify WHERE side=? AND real_path=?', old)
        except sqlite3.OperationalError as e:
            if 'no such table' not in str(e).lower():
                raise

    def set_kind(self, key: str, kind: str) -> None:
        """0.10.0: the kind of a row after a Downloads inbox move (it follows the new model-type folder)."""
        conn = self._conn()
        with conn:
            conn.execute('UPDATE files SET kind=? WHERE key=?', (kind, key))
        self._bump()

    def delete_key(self, key: str) -> int:
        """Drop one row (the file went to the holding folder)."""
        conn = self._conn()
        with conn:
            cur = conn.execute('DELETE FROM files WHERE key=?', (key,))
        self._bump()
        return cur.rowcount

    def links_lost(self, side: str, real_path: str) -> None:
        """A file action took this real file away: its listed links are broken from now on, as the next scan would store
        them (size 0, an error, no current hash). Their header data stays for links_back; a link whose file was already
        damaged gets another error, so that links_back never makes it look healthy."""
        conn = self._conn()
        with conn:
            n = conn.execute("UPDATE files SET size=0, error=CASE WHEN header_ok=1 THEN ? ELSE 'the link points to a "
                             "missing file' END, header_ok=0, hash_state=CASE WHEN sha256<>'' THEN 'stale' ELSE 'none' "
                             'END WHERE side=? AND real_path=? AND is_link=1 AND size>0',
                             (LINK_LOST, side, real_path)).rowcount
        if n:
            self._bump()

    def links_back(self, side: str, real_path: str, size: int, mtime: float) -> None:
        """The file links_lost took from its links is at this place again (a restore, a rename back). Another file there
        (another mtime) changes nothing: the next scan reads it."""
        conn = self._conn()
        with conn:
            n = conn.execute("UPDATE files SET size=?, error='', header_ok=1, hash_state=CASE WHEN sha256<>'' AND "
                             "sha_size=? AND ABS(sha_mtime-?)<? THEN 'done' ELSE hash_state END "
                             'WHERE side=? AND real_path=? AND is_link=1 AND size=0 AND error=? AND ABS(mtime-?)<?',
                             (size, size, mtime, MTIME_TOLERANCE, side, real_path, LINK_LOST, mtime,
                              MTIME_TOLERANCE)).rowcount
        if n:
            self._bump()

    # ---- reading

    def all_files(self) -> list[dict]:
        """Every row. The values of the JSON columns are shared between calls and rows (read only): the page reads all
        rows again after each change of the index, and nearly all of that text is what it was the last time."""
        before, now = self._parsed, {}
        share: dict = {}  # strings the newly read metadata have in common
        out = []
        for row in self._conn().execute('SELECT * FROM files'):
            d = dict(row)
            for c in JSON_COLUMNS:
                raw = d.get(c)
                if not raw:
                    d[c] = None
                    continue
                key = _parsed_key(raw)
                value = now.get(key, _UNREAD)
                if value is _UNREAD:
                    value = before.get(key, _UNREAD)
                    if value is _UNREAD:
                        try:
                            value = json.loads(raw)
                        except ValueError:
                            value = None
                        if c == 'meta' and isinstance(value, dict):
                            value = _share_strings(value, share)
                    now[key] = value
                d[c] = value
            if d.get('meta') is None:
                d['meta'] = {}
            for c in BOOL_COLUMNS:
                d[c] = bool(d.get(c))
            out.append(d)
        self._parsed = now  # only what the index holds now; swapped whole, other threads may be reading the old one
        return out

    def light_rows(self) -> list[dict]:
        """all_files() (same rows, same order) with only LIGHT_COLUMNS: without the headers' metadata, which is most of
        the index. For the jobs that go through every file and need no metadata."""
        return list(self.iter_light_rows())

    def iter_light_rows(self) -> Iterator[dict]:
        """light_rows() one row at a time, for a job that keeps few of them. Read it to the end before writing."""
        for r in self._conn().execute('SELECT %s FROM files ORDER BY rowid' % ', '.join(LIGHT_COLUMNS)):
            d = dict(r)
            try:
                d['run'] = json.loads(d['run']) if d['run'] else None
            except ValueError:
                d['run'] = None
            d['is_link'], d['header_ok'] = bool(d['is_link']), bool(d['header_ok'])
            yield d

    _UNHASHED = "FROM files WHERE sha256 IS NULL OR sha256='' OR hash_state IN ('stale', 'error') ORDER BY rowid"

    def unhashed_files(self) -> list[dict]:
        """The rows without a current hash, in the order of all_files()."""
        return [self._row(r) for r in self._conn().execute('SELECT * ' + self._UNHASHED)]

    def unhashed_for_queue(self) -> list[dict]:
        """unhashed_files() (same rows, same order) with only what the hash queue reads: without the metadata."""
        return [dict(r) for r in self._conn().execute(
            'SELECT key, side, root_id, size, is_link, error, real_path ' + self._UNHASHED)]

    def get(self, key: str) -> dict | None:
        row = self._conn().execute('SELECT * FROM files WHERE key=?', (key,)).fetchone()
        return self._row(row) if row else None

    def keys_for_root(self, root_id: str) -> list[str]:
        return [r['key'] for r in self._conn().execute('SELECT key FROM files WHERE root_id=?', (root_id,))]

    def has_rows(self, root_id: str) -> bool:
        """Does the index hold at least one row of this root? (One indexed look-up, not a list of the keys.)"""
        return self._conn().execute('SELECT 1 FROM files WHERE root_id=? LIMIT 1', (root_id,)).fetchone() is not None

    def rows_by_real(self, side: str, real_path: str) -> list[dict]:
        return [self._row(r) for r in
                self._conn().execute('SELECT * FROM files WHERE side=? AND real_path=?', (side, real_path))]

    def count(self) -> int:
        return int(self._conn().execute('SELECT COUNT(*) AS n FROM files').fetchone()['n'])

    # ---- hashes and runs

    def set_hash(self, side: str, real_path: str, sha256: str, size: int, mtime: float) -> list[str]:
        """Store a hash for every row that is this real file (links included) and whose current size and mtime are
        the ones the hash was made at. A row a scan has since updated to a newer size or mtime is left alone (the
        scan already made its old hash stale). Returns the keys that took the hash."""
        conn = self._conn()
        where = "side=? AND real_path=? AND size=? AND ABS(mtime-?) < ?"
        args = (side, real_path, size, mtime, HASH_MTIME_TOLERANCE)
        update = ("UPDATE files SET sha256=?, hash_state='done', hash_error=NULL, sha_size=?, sha_mtime=? WHERE "
                  + where)
        values = (sha256, size, mtime) + args
        if USE_RETURNING:
            # One statement: the keys returned are exactly the rows that took the hash, even when a scan updates
            # a row at the same moment (a SELECT first and an UPDATE after could disagree).
            try:
                keys = [r['key'] for r in conn.execute(update + ' RETURNING key', values).fetchall()]
                total = self._count_real(conn, side, real_path)
                conn.commit()
            except BaseException:
                conn.rollback()
                raise
        else:  # SQLite older than 3.35: the same, as one transaction that takes the write lock first
            conn.execute('BEGIN IMMEDIATE')
            try:
                keys = [r['key'] for r in conn.execute('SELECT key FROM files WHERE ' + where, args)]
                if keys:
                    conn.execute(update, values)
                total = self._count_real(conn, side, real_path)
                conn.commit()
            except BaseException:
                conn.rollback()
                raise
        if len(keys) < total:
            log.info('hash of %s was made at an older size or time than %d of its rows now have: left alone',
                     real_path, total - len(keys))
        if keys:
            self._bump()
        return keys

    @staticmethod
    def _count_real(conn: sqlite3.Connection, side: str, real_path: str) -> int:
        return int(conn.execute('SELECT COUNT(*) AS n FROM files WHERE side=? AND real_path=?',
                                (side, real_path)).fetchone()['n'])

    def set_hash_error(self, side: str, real_path: str, message: str, size=None, mtime=None) -> None:
        """Mark the rows of this real file as failed. With size and mtime (the ones the failed attempt started from)
        only the rows that still have them are marked: a row a rescan has since changed keeps its newer state."""
        conn = self._conn()
        with conn:
            if size is not None and mtime is not None:
                conn.execute("UPDATE files SET hash_state='error', hash_error=? WHERE side=? AND real_path=? "
                             "AND size=? AND ABS(mtime-?) < ?",
                             (message[:300], side, real_path, int(size), float(mtime), HASH_MTIME_TOLERANCE))
            else:
                conn.execute("UPDATE files SET hash_state='error', hash_error=? WHERE side=? AND real_path=?",
                             (message[:300], side, real_path))
        self._bump()

    def set_runs(self, runs: dict) -> None:
        """runs: key -> run dict or None, for the keys that changed."""
        conn = self._conn()
        with conn:
            for key, run in runs.items():
                conn.execute('UPDATE files SET run=? WHERE key=?', (json.dumps(run) if run else None, key))
        self._bump()

    # ---- Civitai cache

    def get_civitai(self, sha256: str) -> dict | None:
        row = self._conn().execute('SELECT json, checked_at FROM civitai WHERE sha256=?', (sha256,)).fetchone()
        if not row:
            return None
        try:
            data = json.loads(row['json'])
        except ValueError:
            return None
        if isinstance(data, dict):
            data.setdefault('checked_at', row['checked_at'])
            return data
        return None

    def put_civitai(self, sha256: str, data: dict) -> None:
        conn = self._conn()
        with conn:
            conn.execute('INSERT OR REPLACE INTO civitai(sha256, json, checked_at) VALUES (?, ?, ?)',
                         (sha256, json.dumps(data), data.get('checked_at') or time.time()))
        self._bump()

    # ---- Civitai version lists (0.8.0): one row per Civitai model number

    def get_update(self, model_id: int) -> dict | None:
        try:
            row = self._conn().execute('SELECT json, checked_at FROM civitai_updates WHERE model_id=?',
                                       (int(model_id),)).fetchone()
        except sqlite3.OperationalError:  # no such table: an index that was not migrated
            return None
        if not row:
            return None
        try:
            data = json.loads(row['json'])
        except (ValueError, TypeError):
            return None
        if isinstance(data, dict):
            data['checked_at'] = row['checked_at']
            return data
        return None

    def put_update(self, model_id: int, data: dict, checked_at: float | None = None) -> None:
        if not self._repair:
            return  # the settings-problem state: the index is not changed
        conn = self._conn()
        try:
            old = conn.execute('SELECT json FROM civitai_updates WHERE model_id=?', (int(model_id),)).fetchone()
            conn.execute('INSERT OR REPLACE INTO civitai_updates(model_id, json, checked_at) VALUES (?, ?, ?)',
                         (int(model_id), json.dumps(data), checked_at or time.time()))
            conn.commit()
        except sqlite3.OperationalError:
            conn.rollback()
            return
        if old is None or not self._same_answer(old['json'], data):
            self._bump()  # the same answer again (the daily check) only gets a new checked_at, which nothing shows

    @staticmethod
    def _same_answer(old_json: str, data: dict) -> bool:
        try:
            old, new = json.loads(old_json), json.loads(json.dumps(data))
        except (ValueError, TypeError):
            return False
        if not isinstance(old, dict) or not isinstance(new, dict):
            return False
        old.pop('checked_at', None)
        new.pop('checked_at', None)
        return old == new

    def update_map(self) -> dict[int, dict]:
        out: dict[int, dict] = {}
        try:
            rows = self._conn().execute('SELECT model_id, json, checked_at FROM civitai_updates').fetchall()
        except sqlite3.OperationalError:
            return out
        for row in rows:
            try:
                data = json.loads(row['json'])
            except (ValueError, TypeError):
                continue
            if isinstance(data, dict):
                data['checked_at'] = row['checked_at']
                out[row['model_id']] = data
        return out

    # ---- pickle check cache (0.3.0): one row per file key, valid while the file keeps its size and mtime

    def put_pickle(self, key: str, size: int, mtime: float, verdict: str, result: dict, rules=None) -> None:
        """rules: the version of the scanner rules that made the verdict; it is kept in the json column under
        '_rules' (no schema change: an old row simply has none, and pickle_map reports rules None for it)."""
        if not self._repair:
            return  # the settings-problem state: the index is not changed
        conn = self._conn()
        stored = dict(result)
        if rules is not None:
            stored['_rules'] = rules
        with conn:
            conn.execute('INSERT OR REPLACE INTO pickle_scans(key, size, mtime, verdict, json, checked_at) '
                         'VALUES (?, ?, ?, ?, ?, ?)', (key, int(size), float(mtime), verdict, json.dumps(stored), time.time()))
        self._bump()

    def forget_pickle(self, keys) -> None:
        """Drop the pickle check's answers for these files, so they are checked again (0.17.0: a repaired file has
        other contents at the same size and time)."""
        if not self._repair:
            return
        conn = self._conn()
        with conn:
            conn.executemany('DELETE FROM pickle_scans WHERE key=?', [(k,) for k in keys])
        self._bump()

    def pickle_map(self) -> dict[str, dict]:
        """key -> {'size', 'mtime', 'verdict', 'result'}. A row whose JSON cannot be read is left out (the file is checked
        again)."""
        out: dict[str, dict] = {}
        try:
            rows = self._conn().execute('SELECT key, size, mtime, verdict, json FROM pickle_scans').fetchall()
        except sqlite3.OperationalError:  # no such table: an index that was not migrated
            return out
        for row in rows:
            entry = self._pickle_entry(row)
            if entry is not None:
                out[row['key']] = entry
        return out

    def get_pickle(self, key: str) -> dict | None:
        """pickle_map()'s entry of one file, or None."""
        try:
            row = self._conn().execute('SELECT key, size, mtime, verdict, json FROM pickle_scans WHERE key=?',
                                       (key,)).fetchone()
        except sqlite3.OperationalError:  # no such table: an index that was not migrated
            return None
        return self._pickle_entry(row) if row else None

    @staticmethod
    def _pickle_entry(row: sqlite3.Row) -> dict | None:
        try:
            result = json.loads(row['json'])
        except (ValueError, TypeError):
            return None
        if not isinstance(result, dict):
            return None
        rules = result.pop('_rules', None)  # None: a row made before the rules were versioned
        return {'size': row['size'], 'mtime': row['mtime'], 'verdict': row['verdict'], 'result': result, 'rules': rules}

    def clear_unchecked_pickle(self) -> int:
        """Forget the files that could not be read last time, so the next pass reads them again."""
        if not self._repair:
            return 0
        conn = self._conn()
        with conn:
            cur = conn.execute("DELETE FROM pickle_scans WHERE verdict='unchecked'")
        if cur.rowcount:
            self._bump()
        return cur.rowcount

    def prune_pickle(self) -> int:
        """Drop the check results of files that are no longer in the index (rows only)."""
        if not self._repair:
            return 0
        conn = self._conn()
        with conn:
            cur = conn.execute('DELETE FROM pickle_scans WHERE key NOT IN (SELECT key FROM files)')
        if cur.rowcount:
            self._bump()
        return cur.rowcount

    # ---- disk health re-check (0.6.0): one row per real file, valid while size, mtime and the expected hash match

    def put_verify(self, side: str, real_path: str, size: int, mtime: float, expected: str, found: str | None,
                   state: str, error: str | None = None) -> bool:
        """Store one re-check result. Only when the file's rows still have the size and mtime the read started from
        (a rescan has seen a change otherwise: the file is hashed again the normal way). Never touches the hash.
        False when nothing was stored (settings-problem state, no such table, rows changed)."""
        if not self._repair:
            return False
        conn = self._conn()
        try:
            rows = conn.execute('SELECT size, mtime, sha256 FROM files WHERE side=? AND real_path=?',
                                (side, real_path)).fetchall()
            if not any(same_stat(r['size'], r['mtime'], size, mtime) and r['sha256'] == expected for r in rows):
                return False
            conn.execute('INSERT OR REPLACE INTO verify(side, real_path, checked_at, size, mtime, expected, found, '
                         'state, error) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
                         (side, real_path, time.time(), int(size), float(mtime), expected, found, state,
                          (error or '')[:300] or None))
            conn.commit()
        except sqlite3.OperationalError as e:
            conn.rollback()
            if 'no such table' in str(e).lower():
                return False
            raise
        self._bump()
        return True

    def verify_map(self) -> dict[tuple, dict]:
        """(side, real_path) -> the stored re-check row as a dict. Not filtered for staleness (the caller compares)."""
        out: dict[tuple, dict] = {}
        try:
            rows = self._conn().execute('SELECT side, real_path, checked_at, size, mtime, expected, found, state, '
                                        'error FROM verify').fetchall()
        except sqlite3.OperationalError:  # no such table: an index that was not migrated
            return out
        for r in rows:
            out[(r['side'], r['real_path'])] = dict(r)
        return out

    def get_verify(self, side: str, real_path: str) -> dict | None:
        try:
            row = self._conn().execute('SELECT side, real_path, checked_at, size, mtime, expected, found, state, '
                                       'error FROM verify WHERE side=? AND real_path=?', (side, real_path)).fetchone()
        except sqlite3.OperationalError:
            return None
        return dict(row) if row else None

    def set_verify_ok(self, side: str, real_path: str) -> None:
        """Mark a stored result ok (after Accept the new contents)."""
        if not self._repair:
            return
        conn = self._conn()
        try:
            conn.execute("UPDATE verify SET state='ok', error=NULL, expected=found WHERE side=? AND real_path=?",
                         (side, real_path))
            conn.commit()
        except sqlite3.OperationalError:
            conn.rollback()
            return
        self._bump()

    def forget_contents(self, files) -> None:
        """It is not known what is in these files ((side, real_path) pairs) any more: their stored hash and their
        re-check result go, in one step, so they count as not hashed (0.17.0: a repair that was given up). Raises when
        it cannot be written."""
        if not self._repair:
            raise RuntimeError('the index cannot be changed now')
        files = list(files)
        conn = self._conn()
        with conn:
            conn.executemany("UPDATE files SET sha256=NULL, hash_state='none', hash_error=NULL, sha_size=NULL, "
                             'sha_mtime=NULL WHERE side=? AND real_path=?', files)
            conn.executemany('DELETE FROM verify WHERE side=? AND real_path=?', files)
            conn.executemany('DELETE FROM pickle_scans WHERE key IN '
                             '(SELECT key FROM files WHERE side=? AND real_path=?)', files)
        self._bump()

    def prune_verify(self) -> int:
        """Drop the results of files that are no longer in the index (rows only)."""
        if not self._repair:
            return 0
        conn = self._conn()
        try:
            cur = conn.execute('DELETE FROM verify WHERE NOT EXISTS (SELECT 1 FROM files f WHERE f.side=verify.side '
                               'AND f.real_path=verify.real_path)')
            conn.commit()
        except sqlite3.OperationalError:
            conn.rollback()
            return 0
        if cur.rowcount:
            self._bump()
        return cur.rowcount

    # ---- workflow files (0.7.0): one row per *.json file of a workflow folder, valid while size and mtime match

    def workflow_rows(self) -> list[dict]:
        """Every stored workflow file: side, path, folder_id, name, size, mtime, kind, refs (a list), error. A row whose
        refs cannot be read has none."""
        try:
            rows = self._conn().execute('SELECT side, path, folder_id, name, size, mtime, kind, refs, error '
                                        'FROM workflows').fetchall()
        except sqlite3.OperationalError:  # no such table: an index that was not migrated
            return []
        out = []
        for r in rows:
            d = dict(r)
            try:
                refs = json.loads(d['refs']) if d['refs'] else []
            except (ValueError, TypeError):
                refs = []
            d['refs'] = refs if isinstance(refs, list) else []
            out.append(d)
        return out

    def workflow_known(self, folder_id: str) -> dict[str, tuple]:
        """path -> (size, mtime) of the stored files of one folder (what a scan may skip when unchanged)."""
        try:
            # a file that could not be opened (workflows.UNREADABLE) was not read: it is tried again
            rows = self._conn().execute("SELECT path, size, mtime FROM workflows WHERE folder_id=? AND "
                                        "IFNULL(error, '') NOT LIKE 'The file could not be read%'",
                                        (folder_id,)).fetchall()
        except sqlite3.OperationalError:
            return {}
        return {r['path']: (r['size'], r['mtime']) for r in rows}

    def put_workflows(self, folder_id: str, side: str, rows: list[dict], scan_id: int) -> None:
        """Store parsed workflow files (replacing a row of the same side and path). Nothing in the settings-problem
        state or without the table."""
        if not self._repair or not rows:
            return
        conn = self._conn()
        try:
            for r in rows:
                name = os.path.basename(r['path'].replace('\\', '/'))
                conn.execute('INSERT OR REPLACE INTO workflows(side, path, folder_id, name, size, mtime, kind, refs, '
                             'error, seen) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
                             (side, r['path'], folder_id, name, int(r['size']), float(r['mtime']), r.get('kind') or '',
                              json.dumps(r.get('refs') or []), (r.get('error') or '')[:300], int(scan_id)))
            conn.commit()
        except sqlite3.OperationalError as e:
            conn.rollback()
            if 'no such table' in str(e).lower():
                return
            raise
        self._bump()

    def workflow_paths(self, folder_id: str) -> set[str]:
        try:
            return {r['path'] for r in self._conn().execute('SELECT path FROM workflows WHERE folder_id=?', (folder_id,))}
        except sqlite3.OperationalError:
            return set()

    def reread_workflows(self, folder_id: str) -> None:
        """The next scan reads every file of this folder again: its rows stay, with a time no file has."""
        conn = self._conn()
        try:
            conn.execute('UPDATE workflows SET mtime=-1 WHERE folder_id=?', (folder_id,))
            conn.commit()
        except sqlite3.OperationalError:
            conn.rollback()

    def touch_workflows(self, folder_id: str, side: str, paths: list[str], scan_id: int) -> None:
        """The files a scan saw unchanged: they stay (their `seen` becomes this scan's)."""
        if not self._repair or not paths:
            return
        conn = self._conn()
        try:
            conn.executemany('UPDATE workflows SET seen=?, folder_id=? WHERE side=? AND path=?',
                             [(int(scan_id), folder_id, side, p) for p in paths])
            conn.commit()
        except sqlite3.OperationalError:
            conn.rollback()

    def finish_workflow_folder(self, folder_id: str, scan_id: int) -> int:
        """After a complete scan of a folder: forget its files this scan did not see (rows only)."""
        if not self._repair:
            return 0
        conn = self._conn()
        try:
            cur = conn.execute('DELETE FROM workflows WHERE folder_id=? AND seen IS NOT ?', (folder_id, int(scan_id)))
            conn.commit()
        except sqlite3.OperationalError:
            conn.rollback()
            return 0
        if cur.rowcount:
            self._bump()
        return cur.rowcount

    def delete_workflow_folder(self, folder_id: str) -> int:
        """Forget every stored file of a folder that was turned off or removed, and its scanned marker (rows only)."""
        if not self._repair:
            return 0
        conn = self._conn()
        try:
            cur = conn.execute('DELETE FROM workflows WHERE folder_id=?', (folder_id,))
            mark = conn.execute('DELETE FROM workflow_scanned WHERE folder_id=?', (folder_id,))
            conn.commit()
        except sqlite3.OperationalError:
            conn.rollback()
            return 0
        if cur.rowcount or mark.rowcount:
            self._bump()
        return cur.rowcount

    def delete_workflow_side(self, side: str) -> int:
        """Forget the stored workflow files and scanned markers of one side (the WSL distro changed; rows only)."""
        if not self._repair:
            return 0
        conn = self._conn()
        try:
            cur = conn.execute('DELETE FROM workflows WHERE side=?', (side,))
            mark = conn.execute('DELETE FROM workflow_scanned WHERE side=?', (side,))
            conn.commit()
        except sqlite3.OperationalError:
            conn.rollback()
            return 0
        if cur.rowcount or mark.rowcount:
            self._bump()
        return cur.rowcount

    def workflow_scanned_ids(self) -> set:
        """The ids of the workflow folders whose last scan was complete."""
        try:
            return {r['folder_id'] for r in self._conn().execute('SELECT folder_id FROM workflow_scanned').fetchall()}
        except sqlite3.OperationalError:
            return set()

    def set_workflow_scanned(self, folder_id: str, side: str, scanned: bool) -> None:
        """Record (or clear) that a folder was read completely. Nothing in the settings-problem state."""
        if not self._repair:
            return
        conn = self._conn()
        try:
            if scanned:
                row = conn.execute('SELECT side FROM workflow_scanned WHERE folder_id=?', (folder_id,)).fetchone()
                if row is not None and row['side'] == side:
                    return  # known already (every rescan says so again): nothing changed
                cur = conn.execute('INSERT OR REPLACE INTO workflow_scanned(folder_id, side) VALUES (?, ?)',
                                   (folder_id, side))
            else:
                cur = conn.execute('DELETE FROM workflow_scanned WHERE folder_id=?', (folder_id,))
            conn.commit()
        except sqlite3.OperationalError:
            conn.rollback()
            return
        if cur.rowcount:
            self._bump()

    def keep_workflow_folders(self, folder_ids) -> int:
        """Forget the stored files of every folder not in `folder_ids` (turned off, or removed from the settings)."""
        if not self._repair:
            return 0
        ids = list(folder_ids)
        conn = self._conn()
        try:
            if ids:
                marks = ','.join('?' * len(ids))
                cur = conn.execute('DELETE FROM workflows WHERE folder_id NOT IN (%s)' % marks, ids)
                mark = conn.execute('DELETE FROM workflow_scanned WHERE folder_id NOT IN (%s)' % marks, ids)
            else:
                cur = conn.execute('DELETE FROM workflows')
                mark = conn.execute('DELETE FROM workflow_scanned')
            conn.commit()
        except sqlite3.OperationalError:
            conn.rollback()
            return 0
        if cur.rowcount or mark.rowcount:
            self._bump()
        return cur.rowcount

    def civitai_map(self) -> dict[str, dict]:
        """sha256 -> Civitai's stored answer. The answers are shared between calls (read only), like all_files()'s."""
        before, now = self._answers, {}
        out = {}
        for sha, raw, checked_at in self._conn().execute('SELECT sha256, json, checked_at FROM civitai'):
            key = (_parsed_key(raw), checked_at)
            known = before.get(sha)
            if known is None or known[0] != key:
                try:
                    data = json.loads(raw)
                except ValueError:
                    data = None
                if isinstance(data, dict):
                    data.setdefault('checked_at', checked_at)
                known = (key, data)
            now[sha] = known
            if isinstance(known[1], dict):
                out[sha] = known[1]
        self._answers = now
        return out
