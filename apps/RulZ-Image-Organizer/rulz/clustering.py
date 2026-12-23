"""Automatic grouping of faces into people.

Rules that keep the user's corrections intact:
  * Faces assigned by the user (``assigned_by='user'`` with a person) are never moved.
  * A face is never auto-assigned to a person it was rejected from.
  * Faces the user removed from a group may join an *existing* person automatically, but are
    never used to start a brand-new group (otherwise an "ungrouped" cluster would reappear).
  * Videos never change how the faces in photos are grouped (see ``cluster``).
"""
from __future__ import annotations

import hashlib
from typing import Callable

import numpy as np

from .db import Database

CHUNK = 512
SUGGEST_CHUNK = 4096  # rows per block for suggestions(): each block starts all BLAS threads, so small ones cost more
MAX_EXEMPLARS = 400  # per-person sample used for suggestions
BLOCK_CELLS = 1 << 24  # similarity-matrix cells per block (64 MB of float32), so big libraries don't spike RAM


def _rows_per_block(n_cols: int) -> int:
    return max(8, min(CHUNK, BLOCK_CELLS // max(1, n_cols)))


def _components(vecs: np.ndarray, t_link: float) -> np.ndarray:
    """Connected components of "similarity >= t_link". Returns each row's component label: the smallest
    row index in its component.

    Same result as a union-find walking every linked pair, but linked pairs are merged in a few vectorized
    rounds: a big library has tens of millions of them (every pair of photos of the same person), and a
    Python loop over them took minutes.
    """
    n = len(vecs)
    parent = np.arange(n)
    step = _rows_per_block(n)
    for lo in range(0, n, step):
        hi = min(n, lo + step)
        linked = vecs[lo:hi] @ vecs[lo:].T >= t_link  # columns lo.. only: every pair is looked at once
        linked[:, :hi - lo] = np.triu(linked[:, :hi - lo], 1)  # not itself, not pairs already seen
        r, c = np.nonzero(linked)
        r += lo  # in place: one person's many photos make millions of pairs
        c += lo
        _union(parent, r, c)
    return parent


def _union(parent: np.ndarray, u: np.ndarray, v: np.ndarray) -> None:
    """Merge the components of each pair (u[i], v[i]). ``parent`` holds every node's root (always its
    component's smallest index) before and after."""
    while len(u):
        ru, rv = parent[u], parent[v]
        differ = ru != rv
        if not differ.any():
            return
        u, v, ru, rv = u[differ], v[differ], ru[differ], rv[differ]
        # Hook each larger root onto the smallest root it is linked to. Pointers only ever go to smaller
        # indices, so there are no cycles, and each round leaves fewer roots.
        np.minimum.at(parent, np.maximum(ru, rv), np.minimum(ru, rv))
        while True:  # path compression: every node points straight at its root again
            up = parent[parent]
            if np.array_equal(up, parent):
                break
            parent[:] = up


# What says what someone looks like: their faces in photos, and the ones in videos the user put there.
_SURE = "(from_ms IS NULL OR assigned_by='user')"
# For people without any of those: their best face of each video.
_BEST_OF_VIDEOS = """id IN (SELECT id FROM (
    SELECT id, MAX(score * w * h) FROM faces WHERE from_ms IS NOT NULL AND ignored=0 AND embedding IS NOT NULL
        AND person_id IN (
            SELECT person_id FROM faces WHERE from_ms IS NOT NULL AND person_id IS NOT NULL
            EXCEPT SELECT person_id FROM faces WHERE ignored=0 AND (from_ms IS NULL OR assigned_by='user'))
    GROUP BY person_id, photo_id))"""
MIN_ON_SCREEN_MS = 30_000  # someone seen in one video only, for less than this in total, gets no group of their own


def _in_videos(db: Database) -> bool:
    return db.one("SELECT 1 FROM faces WHERE from_ms IS NOT NULL LIMIT 1") is not None


def cluster(db: Database, threshold: float | None = None) -> dict:
    """Give the faces without a person one: someone the library knows, or a new group.

    The faces in photos first, as if there were no videos (but for the faces in them the user put to someone). Then
    the ones in videos: they go to the people there are, or make groups of their own. They are many and often soft or
    turned away, so they are never what photos are compared with."""
    t = threshold if threshold is not None else db.match_threshold()
    before = _state(db, t)
    if before == db.get_setting(_SETTLED):
        return {"assigned": 0, "new_people": 0}
    if not _in_videos(db):
        passes = [("person_id IS NULL", "person_id IS NOT NULL", _two_faces)]
    else:
        passes = [("person_id IS NULL AND from_ms IS NULL", f"person_id IS NOT NULL AND {_SURE}", _two_faces),
                  ("person_id IS NULL AND from_ms IS NOT NULL",
                   f"person_id IS NOT NULL AND ({_SURE} OR {_BEST_OF_VIDEOS})", _seen_enough)]
    assigned = new_people = 0
    for candidates, known, enough in passes:
        a, n = _cluster_pass(db, t, candidates, known, enough)
        assigned, new_people = assigned + a, new_people + n
    db.cleanup_people()
    if not assigned and _state(db, t) == before:  # nothing left to do, until something here changes
        db.set_setting(_SETTLED, before)
    return {"assigned": assigned, "new_people": new_people}


_SETTLED = "grouping_settled"


def _state(db: Database, threshold: float) -> str:
    """A hash of everything grouping goes by. Embeddings, boxes and times aren't in it: a face row never changes
    those. The number in front: raise it when the rules in this file change, so every library is grouped again."""
    h = hashlib.blake2b(repr((1, threshold)).encode(), digest_size=16)
    for sql in ("SELECT id, photo_id, person_id, assigned_by, ignored, score FROM faces ORDER BY id",
                "SELECT face_id, person_id FROM rejections ORDER BY face_id, person_id",
                "SELECT id, fp FROM photos WHERE kind=1 ORDER BY id"):
        rows = db.conn.execute(sql)
        while part := rows.fetchmany(10_000):
            h.update(repr([tuple(r) for r in part]).encode())
    return h.hexdigest()


def _two_faces(_db: Database, face_ids: list[int]) -> bool:
    return len(face_ids) >= 2


def _seen_enough(db: Database, face_ids: list[int]) -> bool:
    """Faces in videos make a new person when they are from two different videos (a copy of one isn't another), or
    when the person is in the one video for a while. Otherwise every passer-by would show up under People."""
    files: dict[str, list[tuple[int, int]]] = {}
    for lo in range(0, len(face_ids), 500):
        part = face_ids[lo:lo + 500]
        for fp, start, end in db.q("SELECT COALESCE(p.fp, p.id), f.from_ms, f.to_ms FROM faces f JOIN photos p "
                                   f"ON p.id=f.photo_id WHERE f.id IN ({','.join('?' * len(part))})", part):
            files.setdefault(fp, []).append((start, end))
    if len(files) != 1:
        return len(files) > 1
    total, until = 0, -1
    for start, end in sorted(next(iter(files.values()))):  # time they are there twice (a mirror) counts once
        total += max(0, end - max(start, until))
        until = max(until, end)
    return total >= MIN_ON_SCREEN_MS


def _cluster_pass(db: Database, t_assign: float, candidates: str, known_where: str,
                  enough: Callable[[Database, list[int]], bool]) -> tuple[int, int]:
    """(faces that got a person, new people). ``candidates`` and ``known_where``: which faces to place, and which to
    compare them with. ``enough``: whether these faces may be a new person."""
    t_link = t_assign + 0.05  # stricter for building new groups, to avoid chaining strangers together

    cand_ids, _, cand = db.embeddings(candidates)
    if len(cand_ids) == 0:
        return 0, 0
    fresh = {r[0] for r in db.q("SELECT id FROM faces WHERE person_id IS NULL AND assigned_by IS NULL")}
    rejected = db.rejected_pairs()

    # ---- 1. match against existing people ------------------------------------
    assignments: dict[int, int] = {}
    known_ids, known_pids, known = db.embeddings(known_where)
    if len(known_ids):
        order = np.argsort(known_pids, kind="stable")
        known_pids, known = known_pids[order], known[order]
        people, starts = np.unique(known_pids, return_index=True)
        centroids = np.add.reduceat(known, starts, axis=0)
        centroids /= np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-6)
        col_of = {int(p): j for j, p in enumerate(people)}
        rejected_cols: dict[int, list[int]] = {}
        for fid, pid in rejected:
            if pid in col_of:
                rejected_cols.setdefault(fid, []).append(col_of[pid])
        step = _rows_per_block(len(known))
        for lo in range(0, len(cand_ids), step):
            block = cand[lo:lo + step]
            cent_sim = block @ centroids.T                                   # [b, P]
            best_single = np.maximum.reduceat(block @ known.T, starts, axis=1)  # [b, P]
            # A face matches a person if it's close to their average face, or very close to one of
            # their faces (helps people whose look varies: glasses, beards, age).
            score = np.maximum(cent_sim, best_single - 0.08)
            for i in range(len(block)):
                fid = int(cand_ids[lo + i])
                s = score[i].copy()
                for j in rejected_cols.get(fid, ()):
                    s[j] = -1
                j = int(np.argmax(s))
                if s[j] < t_assign:
                    continue
                if len(s) > 1:
                    second = np.partition(s, -2)[-2]
                    if s[j] - second < 0.04:  # ambiguous between two people: leave for the user
                        continue
                assignments[fid] = int(people[j])

    # ---- 2. group remaining never-touched faces into new people --------------
    rest = [i for i, fid in enumerate(cand_ids) if int(fid) not in assignments and int(fid) in fresh]
    new_groups: list[list[int]] = []
    if rest:
        sub = cand[rest]
        label = _components(sub, t_link)
        # Components in order of their smallest member, members ascending (as the old union-find gave them).
        order = np.argsort(label, kind="stable")
        bounds = np.flatnonzero(np.diff(label[order])) + 1
        for members in np.split(order, bounds):
            if enough is _two_faces and len(members) < 2:
                continue
            # Drop outliers that only joined through a chain of look-alikes.
            vecs = sub[members]
            cen = vecs.sum(0)
            cen /= max(float(np.linalg.norm(cen)), 1e-6)
            group = [int(cand_ids[rest[m]]) for m in members[vecs @ cen >= t_assign]]
            if enough(db, group):
                new_groups.append(group)

    # ---- 3. write -------------------------------------------------------------
    # The user may have edited faces while this was computed (the UI writes on its own connection), so each
    # write re-checks: still unassigned, not "not a face", not rejected from that person since, and for a
    # new group, never touched by the user (ungrouped faces must not re-form a group).
    with db.transaction():
        live = {r[0] for r in db.q("SELECT id FROM people")}
        n_assigned = db.conn.executemany(
            "UPDATE faces SET person_id=?, assigned_by='auto' WHERE id=? AND person_id IS NULL AND ignored=0 "
            "AND NOT EXISTS(SELECT 1 FROM rejections r WHERE r.face_id=faces.id AND r.person_id=?)",
            [(pid, fid, pid) for fid, pid in assignments.items() if pid in live]).rowcount
        n_new = 0
        for group in new_groups:
            still = []
            for lo in range(0, len(group), 500):
                part = group[lo:lo + 500]
                still += [r[0] for r in db.q(f"SELECT id FROM faces WHERE id IN ({','.join('?' * len(part))}) "
                                             "AND person_id IS NULL AND ignored=0 AND assigned_by IS NULL", part)]
            if not enough(db, still):
                continue  # edits since left too few faces: not a group any more
            pid = db.create_person()
            n_new += 1
            n_assigned += db.conn.executemany("UPDATE faces SET person_id=?, assigned_by='auto' WHERE id=?",
                                              [(pid, fid) for fid in still]).rowcount
    return n_assigned, n_new


def regroup(db: Database, threshold: float | None = None) -> dict:
    """Undo automatic grouping for unnamed groups and run grouping again.

    Named people, groups the user hid or merged (both are decisions of theirs) and every user correction are kept.
    """
    with db.transaction():
        db.x("UPDATE faces SET person_id=NULL, assigned_by=NULL WHERE assigned_by='auto' AND person_id IN "
             "(SELECT id FROM people WHERE name IS NULL AND hidden=0 AND merged=0)")
        db.cleanup_people()
    return cluster(db, threshold)


def suggestions(db: Database, person_id: int, limit: int = 200, threshold: float | None = None
                ) -> list[tuple[int, float]]:
    """Unassigned faces that look like ``person_id`` – for the "Is this them?" review."""
    from . import config

    t = threshold if threshold is not None else config.SUGGEST_THRESHOLD
    _, _, mine = db.embeddings(f"person_id=? AND {_SURE}", (person_id,))
    if len(mine) == 0:  # only in videos so far
        _, _, mine = db.embeddings(f"person_id=? AND {_BEST_OF_VIDEOS}", (person_id,))
    if len(mine) == 0:
        return []
    cand_ids, _, cand = db.embeddings("person_id IS NULL")
    if len(cand_ids) == 0:
        return []
    rejected = np.fromiter((r[0] for r in db.q("SELECT face_id FROM rejections WHERE person_id=?", (person_id,))),
                           np.int64)
    cen = mine.sum(0)
    cen /= max(float(np.linalg.norm(cen)), 1e-6)
    if len(mine) > MAX_EXEMPLARS:
        # Comparing against thousands of faces is slow and adds little: an even spread is enough.
        mine = mine[np.linspace(0, len(mine) - 1, MAX_EXEMPLARS).astype(np.int64)]
    score = np.concatenate([np.maximum(block @ cen, (block @ mine.T).max(1) - 0.08)
                            for block in (cand[lo:lo + SUGGEST_CHUNK] for lo in range(0, len(cand), SUGGEST_CHUNK))])
    keep = (score >= t) & ~np.isin(cand_ids, rejected)
    order = np.argsort(-score[keep], kind="stable")[:limit]
    return [(int(f), float(s)) for f, s in zip(cand_ids[keep][order], score[keep][order])]
