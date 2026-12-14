"""Disk health re-check (0.6.0): finds files whose bytes changed on disk while their size and modified time did not.

This module holds the decisions: which files are due, how a read is judged, what is stored, and what the page shows.
The reading itself is done by the hash worker (hashing.py: a second kind of job). Nothing here changes a model file,
and a re-check never touches a file's stored hash: the only thing it writes is the `verify` table of the index (and,
when the user accepts new contents, the hash through Index.set_hash)."""
from __future__ import annotations

import logging

from .index import HASH_MTIME_TOLERANCE, same_stat

log = logging.getLogger(__name__)

FLAG = 'changed on disk'
GB = 1024 ** 3


def hash_is_current(row: dict) -> bool:
    """The row has a hash made at the size and mtime the row has now."""
    if not row.get('sha256') or row.get('hash_state') != 'done':
        return False
    if row.get('size') is None or row.get('sha_size') is None or int(row['sha_size']) != int(row['size']):
        return False
    if row.get('mtime') is None or row.get('sha_mtime') is None:
        return False
    return abs(float(row['sha_mtime']) - float(row['mtime'])) < HASH_MTIME_TOLERANCE


def valid_result(row: dict, vrow: dict | None) -> dict | None:
    """The stored re-check row when it still describes this file: same size and mtime as the file row, and made for the
    hash the row has now. Anything else is stale and ignored (it is replaced at the next check)."""
    if not vrow or not hash_is_current(row):
        return None
    if not same_stat(row.get('size'), row.get('mtime'), vrow.get('size'), vrow.get('mtime')):
        return None
    if vrow.get('expected') != row.get('sha256'):
        return None
    return vrow


def public(vrow: dict | None) -> dict | None:
    """What a record carries: verify: {'state', 'checked_at', 'expected', 'found', 'error'} (or None)."""
    if not vrow:
        return None
    return {'state': vrow.get('state'), 'checked_at': vrow.get('checked_at'), 'expected': vrow.get('expected'),
            'found': vrow.get('found'), 'error': vrow.get('error')}


def job_from_row(row: dict) -> dict:
    return {'key': row['key'], 'side': row['side'], 'path': row['path'], 'real_path': row['real_path'],
            'name': row.get('name') or '', 'size': int(row.get('size') or 0), 'mtime': row.get('mtime'),
            'expected': row['sha256']}


def due_rows(rows: list[dict], vmap: dict, enabled: set, budget_bytes: int) -> list[dict]:
    """The rows a run checks, in order: files with a current hash in a source that is turned on, once for each real
    file (a link to another indexed file is checked through the real file's own row), oldest check first (never
    checked, and a stale result, count as oldest), then smallest first, until the byte budget is used up. The file
    that crosses the budget is still checked whole; the rest wait for the next run."""
    on = {(r['side'], r['path']) for r in rows if r['root_id'] in enabled}
    chosen: dict[tuple, dict] = {}
    for r in rows:
        if r['root_id'] not in enabled or not hash_is_current(r):
            continue
        real = (r['side'], r['real_path'])
        if r.get('is_link') and r['path'] != r['real_path'] and real in on:
            continue  # a second name of an indexed file: its own row is checked
        cur = chosen.get(real)
        if cur is None or (bool(r.get('is_link')), r['key']) < (bool(cur.get('is_link')), cur['key']):
            chosen[real] = r

    def checked(r: dict) -> float:
        v = valid_result(r, vmap.get((r['side'], r['real_path'])))
        return float(v['checked_at'] or 0.0) if v else 0.0

    ordered = sorted(chosen.values(), key=lambda r: (checked(r), int(r.get('size') or 0), r['key']))
    out: list[dict] = []
    used = 0
    for r in ordered:
        if used >= budget_bytes:
            break
        out.append(r)
        used += int(r.get('size') or 0)
    return out


def judge(job: dict, result: dict) -> tuple | None:
    """What a finished read says: (state, found, error) to store, or None when nothing is to be stored.

    result is what the reader returned: {'sha256', 'size', 'mtime'} or {'error': text}. The read counts only when the
    file's size and mtime at the read are still the ones of the index row (the job's); a file that changed while it was
    read, or could not be read, is an error result, never "changed"."""
    if 'error' in result:
        return ('error', None, str(result['error']))
    if not same_stat(job['size'], job['mtime'], result.get('size'), result.get('mtime')):
        return None  # the file is not what the index row says: a rescan will see it, and it is hashed again
    found = result['sha256']
    return ('ok' if found == job['expected'] else 'changed', found, None)


def store(index, job: dict, judged: tuple | None) -> bool:
    """Write one result. Never calls set_hash. A file whose stored result says 'changed' keeps it when the new read
    failed (an error is no proof that the earlier finding was a one-off)."""
    if judged is None:
        return False
    state, found, error = judged
    if state == 'error':
        prev = index.get_verify(job['side'], job['real_path'])
        if prev and prev.get('state') == 'changed' and prev.get('expected') == job['expected'] \
                and same_stat(prev.get('size'), prev.get('mtime'), job['size'], job['mtime']):
            log.warning('re-check of %s failed (%s): the earlier finding is kept', job['path'], error)
            return False
    return index.put_verify(job['side'], job['real_path'], job['size'], job['mtime'], job['expected'], found, state,
                            error)


def next_due(days: int, last_start: float | None, now: float) -> float | None:
    """When the next scheduled run is due (None: never). A missing last start means due as soon as it is allowed."""
    if not isinstance(days, int) or days <= 0:
        return None
    if last_start is None:
        return now
    return last_start + days * 86400.0


def is_due(days: int, last_start: float | None, now: float) -> bool:
    due = next_due(days, last_start, now)
    return due is not None and (last_start is None or now - last_start > days * 86400.0)
