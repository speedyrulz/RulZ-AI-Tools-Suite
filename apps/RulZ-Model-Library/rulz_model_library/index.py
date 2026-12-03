"""The SQLite index: one row per model file, a Civitai cache and the scan log.

WAL mode, one connection per thread (the scanner, the hash worker and the UI's handlers all use it). Only rows are
ever deleted here; model files are never touched."""
from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from pathlib import Path

log = logging.getLogger(__name__)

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

JSON_COLUMNS = ('meta', 'hf', 'run')
BOOL_COLUMNS = ('header_ok', 'is_link')
MTIME_TOLERANCE = 0.002
HASH_MTIME_TOLERANCE = 1e-3
USE_RETURNING = sqlite3.sqlite_version_info >= (3, 35, 0)  # UPDATE ... RETURNING
FILE_COLUMNS = ('key', 'side', 'path', 'name', 'folder', 'root_id', 'root_label', 'rel', 'size', 'mtime', 'format',
                'kind', 'base_model', 'meta', 'tensors', 'header_ok', 'error', 'is_link', 'real_path', 'sig', 'hf')


def same_stat(size_a, mtime_a, size_b, mtime_b) -> bool:
    if size_a is None or size_b is None or mtime_a is None or mtime_b is None:
        return False
    return int(size_a) == int(size_b) and abs(float(mtime_a) - float(mtime_b)) < MTIME_TOLERANCE


class Index:
    def __init__(self, path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._conns: list[sqlite3.Connection] = []
        self._lock = threading.Lock()
        self._revision = 0
        self._closed = False
        self._conn().executescript(SCHEMA)

    # ---- plumbing

    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, 'conn', None)
        if conn is None:
            if self._closed:
                raise RuntimeError('the index is closed')
            conn = sqlite3.connect(str(self.path), timeout=30, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute('PRAGMA journal_mode=WAL')
            conn.execute('PRAGMA synchronous=NORMAL')
            conn.execute('PRAGMA busy_timeout=30000')
            self._local.conn = conn
            with self._lock:
                self._conns.append(conn)
        return conn

    @property
    def revision(self) -> int:
        """Bumped by every write, so callers can cache what they derived from the rows."""
        return self._revision

    def _bump(self) -> None:
        with self._lock:
            self._revision += 1

    def close(self) -> None:
        self._closed = True
        with self._lock:
            conns, self._conns = self._conns, []
        for c in conns:
            try:
                c.close()
            except sqlite3.Error:
                pass
        self._local = threading.local()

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

    # ---- scans

    def begin_scan(self, roots: list[str] | None = None) -> int:
        conn = self._conn()
        cur = conn.execute('INSERT INTO scans(started, roots_json) VALUES (?, ?)',
                           (time.time(), json.dumps(roots or [])))
        conn.commit()
        return int(cur.lastrowid)

    def finish_scan(self, scan_id: int) -> None:
        conn = self._conn()
        conn.execute('UPDATE scans SET finished=? WHERE id=?', (time.time(), scan_id))
        conn.commit()

    def last_finished(self) -> float | None:
        row = self._conn().execute('SELECT MAX(finished) AS f FROM scans').fetchone()
        return row['f'] if row and row['f'] else None

    def upsert_file(self, rec: dict, scan_id: int, commit: bool = True) -> None:
        """Insert or update a scanned file. A changed size or mtime makes an existing hash 'stale'."""
        conn = self._conn()
        old = conn.execute('SELECT sha256, hash_state, hash_error, sha_size, sha_mtime, run FROM files WHERE key=?',
                           (rec['key'],)).fetchone()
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
        cols = ', '.join(values)
        marks = ', '.join('?' for _ in values)
        conn.execute('INSERT OR REPLACE INTO files(%s) VALUES (%s)' % (cols, marks), list(values.values()))
        if commit:
            conn.commit()
        self._bump()

    def commit(self) -> None:
        self._conn().commit()
        self._bump()

    def finish_root(self, root_id: str, scan_id: int) -> int:
        """After a complete scan of a root: drop the rows of that root that scan did not see (rows only)."""
        conn = self._conn()
        cur = conn.execute('DELETE FROM files WHERE root_id=? AND seen_scan IS NOT ?', (root_id, scan_id))
        conn.commit()
        self._bump()
        return cur.rowcount

    def delete_side(self, side: str) -> int:
        """Drop every row of one side (rows only; files are never touched)."""
        conn = self._conn()
        cur = conn.execute('DELETE FROM files WHERE side=?', (side,))
        conn.commit()
        self._bump()
        return cur.rowcount

    def count_side(self, side: str) -> int:
        return int(self._conn().execute('SELECT COUNT(*) AS n FROM files WHERE side=?', (side,)).fetchone()['n'])

    def get_meta(self, key: str) -> str | None:
        row = self._conn().execute('SELECT v FROM meta WHERE k=?', (key,)).fetchone()
        return row['v'] if row else None

    def set_meta(self, key: str, value: str) -> None:
        conn = self._conn()
        conn.execute('INSERT OR REPLACE INTO meta(k, v) VALUES (?, ?)', (key, value))
        conn.commit()

    def delete_root(self, root_id: str) -> int:
        conn = self._conn()
        cur = conn.execute('DELETE FROM files WHERE root_id=?', (root_id,))
        conn.commit()
        self._bump()
        return cur.rowcount

    # ---- rows after a file action (rows only; the action itself changed the file)

    MOVABLE = ('key', 'side', 'path', 'name', 'folder', 'root_id', 'root_label', 'rel', 'real_path', 'is_link',
               'size', 'mtime', 'sha256', 'hash_state', 'hash_error', 'sha_size', 'sha_mtime')

    def move_row(self, old_key: str, new_fields: dict, keep_old: bool = False) -> None:
        """Store the row of old_key under new_fields['key'] with those fields changed; everything else (header
        data, hash, run) is carried over. keep_old: add the new row and keep the old one (a copy whose original
        could not be moved to the holding folder). Raises KeyError when old_key has no row."""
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
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        self._bump()

    def delete_key(self, key: str) -> int:
        """Drop one row (the file went to the holding folder)."""
        conn = self._conn()
        cur = conn.execute('DELETE FROM files WHERE key=?', (key,))
        conn.commit()
        self._bump()
        return cur.rowcount

    def sha_stat(self, key: str) -> tuple:
        """(sha_size, sha_mtime): the size and mtime the stored hash was made at."""
        row = self._conn().execute('SELECT sha_size, sha_mtime FROM files WHERE key=?', (key,)).fetchone()
        return (row['sha_size'], row['sha_mtime']) if row else (None, None)

    # ---- reading

    def all_files(self) -> list[dict]:
        return [self._row(r) for r in self._conn().execute('SELECT * FROM files')]

    def get(self, key: str) -> dict | None:
        row = self._conn().execute('SELECT * FROM files WHERE key=?', (key,)).fetchone()
        return self._row(row) if row else None

    def keys_for_root(self, root_id: str) -> list[str]:
        return [r['key'] for r in self._conn().execute('SELECT key FROM files WHERE root_id=?', (root_id,))]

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

    def set_hash_error(self, side: str, real_path: str, message: str) -> None:
        conn = self._conn()
        conn.execute("UPDATE files SET hash_state='error', hash_error=? WHERE side=? AND real_path=?",
                     (message[:300], side, real_path))
        conn.commit()
        self._bump()

    def set_runs(self, runs: dict) -> None:
        """runs: key -> run dict or None, for the keys that changed."""
        conn = self._conn()
        for key, run in runs.items():
            conn.execute('UPDATE files SET run=? WHERE key=?', (json.dumps(run) if run else None, key))
        conn.commit()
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
        conn.execute('INSERT OR REPLACE INTO civitai(sha256, json, checked_at) VALUES (?, ?, ?)',
                     (sha256, json.dumps(data), data.get('checked_at') or time.time()))
        conn.commit()
        self._bump()

    def civitai_map(self) -> dict[str, dict]:
        out = {}
        for row in self._conn().execute('SELECT sha256, json, checked_at FROM civitai'):
            try:
                data = json.loads(row['json'])
            except ValueError:
                continue
            if isinstance(data, dict):
                data.setdefault('checked_at', row['checked_at'])
                out[row['sha256']] = data
        return out
