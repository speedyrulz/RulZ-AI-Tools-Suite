"""Automatic grouping of faces into people.

Rules that keep the user's corrections intact:
  * Faces assigned by the user (``assigned_by='user'`` with a person) are never moved.
  * A face is never auto-assigned to a person it was rejected from.
  * Faces the user removed from a group may join an *existing* person automatically, but are
    never used to start a brand-new group (otherwise an "ungrouped" cluster would reappear).
  * Videos never change how the faces in photos are grouped (see ``cluster``).
  * Two people the user told apart ("not the same person", see ``not_same`` in db.SCHEMA) are never brought together
    again, whatever the level.

Below grouping is what helps the user to clean up: merge suggestions, likeness, splitting a person, unsorted faces.
"""
from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from . import attributes, config
from .db import Database

CHUNK = 512
SUGGEST_CHUNK = 4096  # rows per block for suggestions(): each block starts all BLAS threads, so small ones cost more
MAX_EXEMPLARS = 400  # per-person sample used for suggestions
BLOCK_CELLS = 1 << 24  # similarity-matrix cells per block (64 MB of float32), so big libraries don't spike RAM
LOCK_CELLS = 1 << 20   # so many of them (a few ms) go through a NumPy call that keeps Python's lock (_best_single)
TREE_FACES = 20_000  # no more faces are compared all with all in _tree (twice as many take four times as long)
# How alike the faces of two groups are on average (_tree), against how alike their average faces are: about half, as
# two photos of one person are far from equal. This times the match level is where two groups are no longer one person.
ON_AVERAGE = 0.5
THREADS_FROM = 1000  # fewer faces are looked through by one thread: quick enough, and nothing has to be waited for
TRIES = 3  # how often a pass goes over the groups again that an answer of the user came in between


class Cancelled(Exception):
    """``should_stop`` said so."""


def _rows_per_block(n_cols: int) -> int:
    return max(8, min(CHUNK, BLOCK_CELLS // max(1, n_cols)))


def _checker(should_stop: Callable[[], bool] | None) -> Callable[[], None]:
    """What raises Cancelled when ``should_stop`` says yes."""
    def check():
        if should_stop is not None and should_stop():
            raise Cancelled

    return check


def _components(vecs: np.ndarray, t_link: float, should_stop: Callable[[], bool] | None = None) -> np.ndarray:
    """Connected components of "similarity >= t_link". Returns each row's component label: the smallest
    row index in its component.

    Same result as a union-find walking every linked pair, but linked pairs are merged in a few vectorized
    rounds: a big library has tens of millions of them (every pair of photos of the same person), and a
    Python loop over them took minutes.
    """
    check = _checker(should_stop)
    n = len(vecs)
    parent = np.arange(n)
    step = _rows_per_block(n)
    for lo in range(0, n, step):
        check()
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


Joins = tuple[np.ndarray, np.ndarray, np.ndarray]


def _looker() -> Callable[[np.ndarray, int], np.ndarray]:
    """What gives ``vecs @ vecs[i]`` in the many small looks of ``_tree``: by all processor threads, or by this one alone.

    The matrix product wakes all threads for a few thousand rows and waits for the last of them. On an idle PC that is
    four times as quick as one thread, next to a scan (or any other program that keeps the cores busy) up to a hundred
    times as slow. So both are timed, and once the threads have lost more than they gained they rest for a second."""
    row, gained, rest_till = math.inf, 0.002, time.perf_counter() + 0.002  # row: seconds this thread takes for one

    def look(vecs: np.ndarray, i: int) -> np.ndarray:
        nonlocal row, gained, rest_till
        start = time.perf_counter()
        if start < rest_till or row == math.inf or len(vecs) < THREADS_FROM:
            sims = np.vecdot(vecs, vecs[i])
            row = min(row, (time.perf_counter() - start) / len(vecs))
            return sims
        sims = vecs @ vecs[i]
        end = time.perf_counter()
        gained = min(gained + row * len(vecs) - (end - start), 0.1)  # hiccups are forgiven, a busy PC is not
        if gained < 0:
            gained, rest_till = 0.002, end + 1  # they get some looks to wake up in
        return sims

    return look


def _tree(vecs: np.ndarray, level: float, apart: np.ndarray | None = None) -> Joins:
    """Join the faces (rows of ``vecs``) that look most alike, then the groups that do, as long as the faces of two
    groups are at least ``level`` (above 0) alike on average. Returns the joins: how alike, a row of the one, a row of
    the other. Those from a higher level up give the groups at that level (``_cut``).

    By the average and not by the best pair, so that one face between two people doesn't join them. The two rows of a
    pair in ``apart`` ([n, 2]) never end up in one group. The faces around each go with the one they look like.

    Works with chains of nearest neighbours: from a group to the one most like it and on, until two are each other's.
    That gives the same groups as always joining the two most alike of all, but takes about 3n looks at n rows and no
    n x n matrix (how alike two groups are on average is the product of their average vectors). Of more than TREE_FACES
    faces an even spread is worked through; each of the others goes with the face it looks most like."""
    apart = np.empty((0, 2), np.int64) if apart is None else np.asarray(apart, np.int64).reshape(-1, 2)
    rows = np.arange(len(vecs))
    if len(vecs) > TREE_FACES:
        must = np.unique(apart)
        free = np.setdiff1d(rows, must, assume_unique=True)
        n = max(1, TREE_FACES - len(must))
        rows = np.union1d(must, free[np.linspace(0, len(free) - 1, n).astype(np.int64)] if len(free) else free)
    taken = rows
    foes: dict[int, set[int]] = {}  # of each group, the ones it must not be joined with
    for a, b in np.searchsorted(rows, apart).tolist():
        foes.setdefault(a, set()).add(b)
        foes.setdefault(b, set()).add(a)
    total, count = vecs[rows].copy(), np.ones(len(rows), np.float32)
    mean = total.copy()
    height = np.full(len(rows), np.inf)  # a group's last join
    done = np.zeros(len(rows), bool)
    joins: list[tuple[float, int, int]] = []
    left, first, chain, look = len(rows), 0, [], _looker()
    while left:
        if not chain:
            if left < 0.6 * len(rows):  # what is done only costs time from here on
                keep = np.flatnonzero(~done)
                to = {k: n for n, k in enumerate(keep.tolist())}
                foes = {to[a]: {to[b] for b in bs if b in to} for a, bs in foes.items() if a in to}
                rows, total, count, mean, height = rows[keep], total[keep], count[keep], mean[keep], height[keep]
                done, first = np.zeros(len(rows), bool), 0
            while done[first]:
                first += 1
            chain.append(first)
        i = chain[-1]
        sims = look(mean, i)  # what is done is all zeros: below every level
        sims[i] = -1
        if foes.get(i):
            sims[list(foes[i])] = -1
        j = int(sims.argmax())
        if len(chain) > 1 and sims[chain[-2]] >= sims[j] - 1e-6:  # of equal ones the last: the chain has to end
            j = chain[-2]
        if sims[j] < level:  # nothing is like this group, and joining others never makes them more like it
            chain.pop()
            done[i], mean[i] = True, 0
            left -= 1
        elif len(chain) == 1 or j != chain[-2]:
            chain.append(j)
        else:
            del chain[-2:]
            how, i, j = float(sims[j]), min(i, j), max(i, j)
            height[i] = min(how, height[i], height[j])  # never above an earlier one, for rounding
            joins.append((height[i], int(rows[i]), int(rows[j])))
            total[i] += total[j]
            count[i] += count[j]
            mean[i] = total[i] / count[i]
            done[j], mean[j] = True, 0
            left -= 1
            for k in foes.pop(j, ()):
                foes[k].discard(j)
                foes[k].add(i)
                foes.setdefault(i, set()).add(k)
    out = (np.array([x[0] for x in joins]), np.array([x[1] for x in joins], np.int64),
           np.array([x[2] for x in joins], np.int64))
    if len(taken) == len(vecs):
        return out
    parts, others = [out], np.setdiff1d(np.arange(len(vecs)), taken, assume_unique=True)
    known, step = vecs[taken].T, _rows_per_block(len(taken))
    for lo in range(0, len(others), step):
        sims = vecs[others[lo:lo + step]] @ known
        best = sims.argmax(1)
        how = sims[np.arange(len(best)), best].astype(np.float64)
        near = how >= level
        parts.append((how[near], taken[best[near]], others[lo:lo + step][near]))
    return tuple(np.concatenate(x) for x in zip(*parts))


def _cut(n: int, joins: Joins, level: float) -> np.ndarray:
    """The groups of ``n`` rows at a level (not below the one the joins were made with), as ``_components`` gives
    them: each row's label is the smallest row of its group."""
    how, u, v = joins
    parent = np.arange(n)
    _union(parent, u[how >= level], v[how >= level])
    return parent


def _by_label(label: np.ndarray) -> list[np.ndarray]:
    """The rows of each group, in the order of their smallest one, rows ascending (as a union-find gives them)."""
    order = np.argsort(label, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(label[order])) + 1)


def _divide(vecs: np.ndarray, apart: np.ndarray, t_assign: float, t_link: float) -> list[np.ndarray]:
    """The groups of a component (faces linked to each other) that holds both ends of a pair in ``apart``. Every face
    goes with the end it is like, and what isn't linked any more without the other side is a group of its own."""
    label = _cut(len(vecs), _tree(vecs, ON_AVERAGE * t_assign, apart), 0)
    return [side[part] for side in _by_label(label) for part in _by_label(_components(vecs[side], t_link))]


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


def cluster(db: Database, threshold: float | None = None, should_stop: Callable[[], bool] | None = None,
            since: int | None = None) -> dict:
    """Give the faces without a person one: someone the library knows, or a new group.

    The faces in photos first, as if there were no videos (but for the faces in them the user put to someone). Then
    the ones in videos: they go to the people there are, or make groups of their own. They are many and often soft or
    turned away, so they are never what photos are compared with.

    ``should_stop`` is asked while the faces are compared, which takes most of the time (the better part of a minute
    with a hundred thousand of them). When it says yes, Cancelled is raised: the next call goes on with the faces that
    have no person yet.

    ``since``: the newest face an earlier pass knew. Only the faces found after it are placed then, and the older ones
    that look like one of them or are in a "not the same person" answer: thousands that no pass could place are not
    compared with everyone again. It is for the passes while a scan runs. One without it has to follow, as an older
    face can look like someone only by now."""
    t = threshold if threshold is not None else db.match_threshold()
    before = _state(db, t) if since is None else None
    if since is None and before == db.get_setting(_SETTLED):
        return {"assigned": 0, "new_people": 0}
    if not _in_videos(db):
        passes = [("person_id IS NULL", "person_id IS NOT NULL", _two_faces)]
    else:
        passes = [("person_id IS NULL AND from_ms IS NULL", f"person_id IS NOT NULL AND {_SURE}", _two_faces),
                  ("person_id IS NULL AND from_ms IS NOT NULL",
                   f"person_id IS NOT NULL AND ({_SURE} OR {_BEST_OF_VIDEOS})", _seen_enough)]
    assigned = new_people = 0
    for candidates, known, enough in passes:
        a, n = _cluster_pass(db, t, candidates, known, enough, should_stop, since)
        assigned, new_people = assigned + a, new_people + n
    db.cleanup_people()
    if since is None and not assigned and _state(db, t) == before:  # nothing left to do, until something here changes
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
    if pairs := db.not_same_pairs():  # a library without any keeps the hash it had before there were any
        h.update(repr(("not the same", pairs)).encode())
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


def _likeness(vecs: np.ndarray, group: np.ndarray) -> np.ndarray:
    """How much each face is like the group, as _cluster_pass compares a face with a person."""
    cen = group.sum(0)
    cen /= max(float(np.linalg.norm(cen)), 1e-6)
    return np.maximum(vecs @ cen, (vecs @ group.T).max(1) - 0.08)


def _keep_apart(assignments: dict[int, int], how: dict[int, float], cand_ids: np.ndarray, cand: np.ndarray,
                pairs: list, owner: dict[int, int], t_assign: float) -> None:
    """Take back what of ``assignments`` (face -> person, ``how``: how alike they are) speaks against the "not the same
    person" ``pairs``. ``owner``: the person each paired face has now.

    Of two paired faces that would go to one person only the better match goes. And a face that looks more like the
    faces that may not go to this person than like the person doesn't go either: they are of the group that was told
    apart, which a regroup dissolves, and only a few of it are in the pairs."""
    row = {int(f): n for n, f in enumerate(cand_ids)}
    rivals: dict[int, set[int]] = {}
    outside: dict[int, set[int]] = {}  # person -> the faces to place that must not go there
    for pair in pairs:
        for f, g in (pair, pair[::-1]):
            if f in row and g in owner:
                outside.setdefault(owner[g], set()).add(f)
            if f in assignments and assignments[f] == assignments.get(g):
                rivals.setdefault(f, set()).add(g)
    went: dict[int, set[int]] = {}
    for f in sorted(rivals, key=lambda f: (-how[f], f)):
        pid = assignments[f]
        if rivals[f] & went.setdefault(pid, set()):
            outside.setdefault(pid, set()).add(f)
            del assignments[f]
        else:
            went[pid].add(f)
    if not outside:
        return
    goes: dict[int, list[int]] = {}
    for f, pid in assignments.items():
        if pid in outside and f not in went.get(pid, ()):
            goes.setdefault(pid, []).append(f)
    for pid, faces in goes.items():
        vecs = cand[[row[f] for f in faces]]
        away = cand[sorted(row[f] for f in outside[pid])]  # they can be of several people
        others = np.max([_likeness(vecs, away[g]) for g in _by_label(
            _cut(len(away), _tree(away, ON_AVERAGE * t_assign), 0))], axis=0)
        mine = np.array([how[f] for f in faces])
        if went.get(pid):
            mine = np.maximum(mine, _likeness(vecs, cand[sorted(row[f] for f in went[pid])]))
        for f, gone in zip(faces, others > mine):
            if gone:
                del assignments[f]


def _best_single(block: np.ndarray, known: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """[b, P]: how alike each row of ``block`` and each person's most similar face are. A person's rows of ``known``
    begin at ``starts``.

    A few rows at a time: NumPy keeps Python's lock during the whole of a reduceat, and the window can't draw or answer
    a click then (up to a fifth of a second for each block, with a hundred thousand faces)."""
    sims = block @ known.T
    best = np.empty((len(sims), len(starts)), sims.dtype)
    step = max(1, LOCK_CELLS // len(known))
    for lo in range(0, len(sims), step):
        np.maximum.reduceat(sims[lo:lo + step], starts, axis=1, out=best[lo:lo + step])
    return best


def _cluster_pass(db: Database, t_assign: float, candidates: str, known_where: str,
                  enough: Callable[[Database, list[int]], bool], should_stop: Callable[[], bool] | None = None,
                  since: int | None = None, tries: int = TRIES) -> tuple[int, int]:
    """(faces that got a person, new people). ``candidates`` and ``known_where``: which faces to place, and which to
    compare them with. ``enough``: whether these faces may be a new person. ``since``: see ``cluster``."""
    t_link = t_assign + 0.05  # stricter for building new groups, to avoid chaining strangers together
    check = _checker(should_stop)

    cand_ids, _, cand = db.embeddings(candidates if since is None else f"{candidates} AND id>{since}")
    if len(cand_ids) == 0:
        return 0, 0
    pairs = db.not_same_pairs()
    if since is not None:
        old_ids, _, old = db.embeddings(f"{candidates} AND id<={since}")
        # Those of the pairs always: they keep a new face away from the person they were told apart from (_keep_apart).
        near = np.isin(old_ids, np.array(pairs, np.int64))
        step = _rows_per_block(len(cand_ids))
        for lo in range(0, len(old_ids), step):
            check()
            near[lo:lo + step] |= (old[lo:lo + step] @ cand.T >= t_link).any(1)
        cand_ids, cand = np.concatenate([old_ids[near], cand_ids]), np.concatenate([old[near], cand])
    fresh = {r[0] for r in db.q("SELECT id FROM faces WHERE person_id IS NULL AND assigned_by IS NULL")}
    rejected = db.rejected_pairs()
    owner = {f: p for f, p in db.q("SELECT id, person_id FROM faces WHERE person_id IS NOT NULL AND id IN "
                                   "(SELECT a FROM not_same UNION SELECT b FROM not_same)")} if pairs else {}
    # A face never goes to a person holding a face it is paired with, just as to one it was rejected from.
    rejected |= {(f, owner[g]) for a, b in pairs for f, g in ((a, b), (b, a)) if g in owner}

    # ---- 1. match against existing people ------------------------------------
    assignments: dict[int, int] = {}
    how: dict[int, float] = {}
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
            check()
            block = cand[lo:lo + step]
            cent_sim = block @ centroids.T                                   # [b, P]
            best_single = _best_single(block, known, starts)                 # [b, P]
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
                how[fid] = float(s[j])
    if pairs and assignments:
        _keep_apart(assignments, how, cand_ids, cand, pairs, owner, t_assign)

    # ---- 2. group remaining never-touched faces into new people --------------
    rest = [i for i, fid in enumerate(cand_ids) if int(fid) not in assignments and int(fid) in fresh]
    new_groups: list[list[int]] = []
    if rest:
        sub = cand[rest]
        label = _components(sub, t_link, should_stop)
        at = {int(cand_ids[i]): n for n, i in enumerate(rest)} if pairs else {}
        torn: dict[int, list[tuple[int, int]]] = {}  # component -> the pairs with both ends in it
        for a, b in pairs:
            if a in at and b in at and label[at[a]] == label[at[b]]:
                torn.setdefault(int(label[at[a]]), []).append((at[a], at[b]))
        groups = []
        for members in _by_label(label):
            inside = torn.get(int(members[0]))
            groups += [members] if inside is None else [
                members[part] for part in _divide(sub[members], np.searchsorted(members, inside), t_assign, t_link)]
        for members in groups:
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
    # new group, never touched by the user (ungrouped faces must not re-form a group). And no two faces the user
    # told apart: the better match is written first, and a new group that has two is worked out again.
    with db.transaction():
        live = {r[0] for r in db.q("SELECT id FROM people")}
        now = db.not_same_pairs()
        sql = ("UPDATE faces SET person_id=?1, assigned_by='auto' WHERE id=?2 AND person_id IS NULL AND ignored=0 "
               "AND NOT EXISTS(SELECT 1 FROM rejections r WHERE r.face_id=faces.id AND r.person_id=?1)")
        if now:
            sql += "".join(f" AND NOT EXISTS(SELECT 1 FROM not_same n JOIN faces g ON g.id=n.{far} "
                           f"WHERE n.{near}=faces.id AND g.person_id=?1)" for near, far in ("ab", "ba"))
        n_assigned = db.conn.executemany(sql, [(assignments[fid], fid) for fid in sorted(
            assignments, key=lambda f: (-how[f], f)) if assignments[fid] in live]).rowcount
        group_of = {fid: n for n, group in enumerate(new_groups) for fid in group} if now != pairs else {}
        again = {group_of[a] for a, b in now if a in group_of and group_of[a] == group_of.get(b)} if group_of else set()
        n_new = 0
        for n, group in enumerate(new_groups):
            if n in again:
                continue
            still = []
            for lo in range(0, len(group), 500):
                part = group[lo:lo + 500]
                # The + makes SQLite look these ids up. Without it, it goes through every face that has no person,
                # for each group again, and the library is locked meanwhile.
                still += [r[0] for r in db.q(f"SELECT id FROM faces WHERE id IN ({','.join('?' * len(part))}) "
                                             "AND +person_id IS NULL AND ignored=0 AND assigned_by IS NULL", part)]
            if not enough(db, still):
                continue  # edits since left too few faces: not a group any more
            pid = db.create_person()
            n_new += 1
            n_assigned += db.conn.executemany("UPDATE faces SET person_id=?, assigned_by='auto' WHERE id=?",
                                              [(pid, fid) for fid in still]).rowcount
    if again and tries > 1:
        more, n = _cluster_pass(db, t_assign, candidates, known_where, enough, should_stop, since, tries - 1)
        return n_assigned + more, n_new + n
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
    t = threshold if threshold is not None else config.SUGGEST_THRESHOLD
    _, _, mine = db.embeddings(f"person_id=? AND {_SURE}", (person_id,))
    if len(mine) == 0:  # only in videos so far
        _, _, mine = db.embeddings(f"person_id=? AND {_BEST_OF_VIDEOS}", (person_id,))
    if len(mine) == 0:
        return []
    cand_ids, _, cand = db.embeddings("person_id IS NULL")
    if len(cand_ids) == 0:
        return []
    # Also the faces of someone the user told apart from this person, where a regroup left them without a person.
    rejected = np.fromiter((r[0] for r in db.q(
        "SELECT face_id FROM rejections WHERE person_id=?1 "
        "UNION SELECT n.a FROM not_same n JOIN faces f ON f.id=n.b WHERE f.person_id=?1 "
        "UNION SELECT n.b FROM not_same n JOIN faces f ON f.id=n.a WHERE f.person_id=?1", (person_id,))), np.int64)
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


# ---- "Same person?" ------------------------------------------------------------------------------------------------
@dataclass
class MergeSuggestion:
    """Two people who look like one: ``a`` and ``b`` are their ids (a < b)."""
    a: int
    b: int
    score: float      # how alike their average faces are, 0 to 1
    together: int     # different photos with both of them in it: 0 or 1 (two or more are never suggested)


MOST_PAIRS = 100_000  # of the people who look alike, the best so many pairs are looked at


def merge_suggestions(db: Database, limit: int = 100) -> list[MergeSuggestion]:
    """Pairs of people who may be the same person, best first: their average faces are at least config.MERGE_THRESHOLD
    alike. Hidden people are left out, and so are two the user told apart (``Database.say_not_same``), and two who were
    seen together: in two or more different photos (copies of a photo count once), or at the same time in a video. Two
    who share one photo come after all others, as it can be a mirror or a picture on the wall. Two people with
    different names are suggested too.

    Reads every face once, so it belongs on a background thread."""
    ids, vecs = _average_faces(db)
    how, i, j = np.empty(0, np.float32), np.empty(0, np.int64), np.empty(0, np.int64)
    step = _rows_per_block(len(ids))
    for lo in range(0, len(ids), step):
        sims = np.triu(vecs[lo:lo + step] @ vecs[lo:].T, 1)
        r, c = np.nonzero(sims >= config.MERGE_THRESHOLD)
        how, i, j = np.append(how, sims[r, c]), np.append(i, r + lo), np.append(j, c + lo)
        if len(how) > 2 * MOST_PAIRS:
            best = np.argpartition(-how, MOST_PAIRS)[:MOST_PAIRS]
            how, i, j = how[best], i[best], j[best]
    order = np.lexsort((j, i, -how))[:MOST_PAIRS]
    how, a, b = how[order], ids[i[order]], ids[j[order]]
    if not len(how):
        return []
    told = db.not_same_people()
    together = _seen_together(db, a, b)
    keep = np.array([(int(x), int(y)) not in told for x, y in zip(a, b)]) & (together < 2)
    how, a, b, together = how[keep], a[keep], b[keep], together[keep]
    first = np.argsort(together, kind="stable")[:limit]
    return [MergeSuggestion(int(a[n]), int(b[n]), min(1.0, float(how[n])), int(together[n])) for n in first]


def _average_faces(db: Database) -> tuple[np.ndarray, np.ndarray]:
    """(ids, average faces) of all people with a face who aren't hidden, by id."""
    ids = np.array([r[0] for r in db.q("SELECT id FROM people WHERE hidden=0 ORDER BY id")], np.int64)
    total = np.zeros((len(ids), 128), np.float32)
    where = f"({_SURE} OR {_BEST_OF_VIDEOS})" if _in_videos(db) else "1"
    rows = db.conn.execute("SELECT person_id, embedding FROM faces WHERE person_id IS NOT NULL AND ignored=0 AND "
                           f"embedding IS NOT NULL AND {where}")
    while part := rows.fetchmany(10_000):
        pids = np.array([r[0] for r in part], np.int64)
        vecs = np.frombuffer(b"".join([r[1] for r in part]), np.float32).reshape(len(part), -1)
        order = np.argsort(pids, kind="stable")
        people, starts = np.unique(pids[order], return_index=True)
        sums = np.add.reduceat(vecs[order], starts, axis=0)
        known = np.isin(people, ids)
        total[np.searchsorted(ids, people[known])] += sums[known]
    size = np.linalg.norm(total, axis=1)
    has = size > 1e-6
    return ids[has], total[has] / size[has, None]


def _seen_together(db: Database, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """For each two people (a[n], b[n]), a < b: in how many different photos both are, and 2 when they are in a video at
    the same time (two people for certain)."""
    ids = np.unique(np.concatenate([a, b]))
    pair = np.searchsorted(ids, a) * len(ids) + np.searchsorted(ids, b)
    by_pair = np.argsort(pair, kind="stable")
    known = pair[by_pair]
    found = np.zeros(len(a), np.int64)

    def which(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Of the people x[n], y[n] (places in ``ids``) the ones that are asked about: their n, and the place in a."""
        code = np.minimum(x, y) * len(ids) + np.maximum(x, y)
        at = np.minimum(np.searchsorted(known, code), len(known) - 1)
        hit = np.flatnonzero(known[at] == code)
        return hit, by_pair[at[hit]]

    # Everyone in each photo, once each; then all pairs of a photo, for all photos with as many people at a time.
    rows = np.array([tuple(r) for r in db.conn.execute(
        "SELECT photo_id, person_id FROM faces WHERE ignored=0 AND person_id IS NOT NULL AND from_ms IS NULL")],
        np.int64).reshape(-1, 2)
    rows = np.unique(rows[np.isin(rows[:, 1], ids)], axis=0)
    photos, starts, counts = np.unique(rows[:, 0], return_index=True, return_counts=True)
    who = np.searchsorted(ids, rows[:, 1])
    seen_photo, seen_pair = [], []
    for k in np.unique(counts[counts > 1]).tolist():
        left, right = np.triu_indices(k, 1)
        of = np.flatnonzero(counts == k)
        step = max(1, (1 << 20) // len(left))
        for lo in range(0, len(of), step):
            part = of[lo:lo + step]
            people = who[starts[part][:, None] + np.arange(k)]
            hit, at = which(people[:, left].ravel(), people[:, right].ravel())
            seen_photo.append(photos[part][hit // len(left)])
            seen_pair.append(at)
    if seen_photo:
        photo, at = np.concatenate(seen_photo), np.concatenate(seen_pair)
        fp: dict[int, object] = {}
        need = np.unique(photo).tolist()
        for lo in range(0, len(need), 500):
            part = need[lo:lo + 500]
            fp.update((r[0], r[1]) for r in db.q(
                f"SELECT id, COALESCE(fp, id) FROM photos WHERE id IN ({','.join('?' * len(part))})", part))
        number: dict[object, int] = {}  # one for all copies of a photo
        same = np.array([number.setdefault(fp.get(p, p), len(number)) for p in photo.tolist()], np.int64)
        np.add.at(found, np.unique(np.stack([at, same], 1), axis=0)[:, 0], 1)

    videos: dict[int, list[tuple[int, int, int]]] = {}
    for pid, *seen in db.conn.execute("SELECT photo_id, person_id, from_ms, to_ms FROM faces WHERE from_ms IS NOT NULL "
                                      "AND ignored=0 AND person_id IS NOT NULL"):
        videos.setdefault(pid, []).append(tuple(seen))
    for seen in videos.values():
        rows = np.array(seen, np.int64)
        rows = rows[np.isin(rows[:, 0], ids)]
        rows = rows[np.argsort(rows[:, 1], kind="stable")]
        who, start, end = np.searchsorted(ids, rows[:, 0]), rows[:, 1], rows[:, 2]
        until = np.searchsorted(start, end, side="right")  # those that begin before this one ends
        for n in np.flatnonzero(until > np.arange(len(rows)) + 1).tolist():
            other = who[n + 1:until[n]]
            _, at = which(np.full(len(other), who[n]), other)
            found[at] = 2
    return found


# ---- which faces look least like the person ------------------------------------------------------------------------
SURE_FACES = 5       # so many faces the user confirmed (or so many clear ones) say what someone looks like
CLEAR_SCORE = 0.88   # how sure the detector is of a clear face ...
CLEAR_PX = 60        # ... and how many pixels its short side has at least


def likeness(db: Database, person_id: int) -> dict[int, float]:
    """How much each face of a person looks like the rest: {face id: -1 to 1}, the wrong ones lowest. Compared with the
    average of the faces in photos the user confirmed, when there are at least 5; else of the clear ones in photos
    (large, not turned far away, the detector is sure), else of all in photos, else of all. A face is never part of
    the average it is compared with. Faces in videos are compared with the same average.

    Left out: faces without an embedding, and an only face, which there is nothing to compare with."""
    rows = db.q("SELECT f.id, f.embedding, f.from_ms, f.assigned_by, f.score, f.yaw, "
                "MIN(f.w * p.width, f.h * p.height) AS px FROM faces f JOIN photos p ON p.id=f.photo_id "
                "WHERE f.person_id=? AND f.ignored=0 AND f.embedding IS NOT NULL ORDER BY f.id", (person_id,))
    if len(rows) < 2:
        return {}
    vecs = np.frombuffer(b"".join([r["embedding"] for r in rows]), np.float32).reshape(len(rows), -1)
    still = np.array([r["from_ms"] is None for r in rows])
    sure = still & np.array([r["assigned_by"] == "user" for r in rows])
    clear = still & np.array([(r["score"] or 0) >= CLEAR_SCORE and abs(r["yaw"] or 0) < attributes.YAW_PROFILE
                              and (r["px"] is None or r["px"] >= CLEAR_PX) for r in rows])
    by = next((w for w in (sure, clear) if w.sum() >= SURE_FACES),
              still if still.sum() > 1 else np.ones(len(rows), bool))
    rest = vecs[by].sum(0) - vecs * by[:, None]  # for each face the average without itself
    size = np.maximum(np.linalg.norm(rest, axis=1), 1e-6)
    return {r["id"]: float(s) for r, s in zip(rows, (vecs * rest).sum(1) / size)}


# ---- splitting a person --------------------------------------------------------------------------------------------
@dataclass
class SplitView:
    """The look-alike groups inside one person at one step of coarser (0) to finer (``steps`` - 1)."""
    clusters: list[list[int]]   # face ids, the largest group first, the faces most like their group first
    unsure: list[int]           # faces that are in no group: too few look like them, or they have no embedding
    step: int
    steps: int                  # at least 1


SPLIT_STEP = 0.05
SPLIT_FINEST = 0.70
_last_tree: tuple | None = None  # (which faces, their joins): the slider asks for the same person again and again


def split_person_clusters(db: Database, person_id: int, step: int | None = None) -> SplitView:
    """Look for more than one person among the faces of ``person_id``: groups of faces that look alike on average
    (``_tree``), from the level at which grouping would take two groups for one person, stricter with each step. A
    finer step only divides the groups of a coarser one, and every step gives other groups than the one before.

    ``step`` None: the first that gives two groups of a useful size (two faces, and with many faces one in a hundred,
    up to ten), or 0 when none does: then there may be one group, or none. A step out of range is the nearest there is.
    Smaller groups are ``unsure``. For a background thread: 20,000 faces take seconds the first time."""
    global _last_tree
    ids, _, vecs = db.embeddings("person_id=? ORDER BY id", (person_id,))
    bare = [r[0] for r in db.q("SELECT id FROM faces WHERE person_id=? AND ignored=0 AND embedding IS NULL ORDER BY id",
                               (person_id,))]
    if not len(ids):
        return SplitView([], bare, 0, 1)
    lowest = ON_AVERAGE * db.match_threshold()
    which = (db.path, lowest, ids.tobytes())
    last = _last_tree  # another thread may replace it any time
    joins = last[1] if last is not None and last[0] == which else _tree(vecs, lowest)
    _last_tree = which, joins
    useful = max(2, min(10, len(ids) // 100))
    views: list[tuple[np.ndarray, np.ndarray]] = []  # (the label of every face, which of the labels are groups)
    for level in np.arange(lowest, max(SPLIT_FINEST, lowest) + 1e-9, SPLIT_STEP):
        label = _cut(len(ids), joins, level)
        groups, sizes = np.unique(label, return_counts=True)
        groups = groups[sizes >= useful]
        label = np.where(np.isin(label, groups), label, -1)
        if views and not len(groups):
            break  # finer than this there are only single faces
        if not views or not np.array_equal(views[-1][0], label):
            views.append((label, groups))
    if step is None:
        step = next((n for n, (_, groups) in enumerate(views) if len(groups) > 1), 0)
    step = max(0, min(step, len(views) - 1))
    label, groups = views[step]
    clusters = []
    for g in groups:
        rows = np.flatnonzero(label == g)
        clusters.append(ids[rows[np.argsort(-(vecs[rows] @ vecs[rows].sum(0)), kind="stable")]].tolist())
    clusters.sort(key=len, reverse=True)
    return SplitView(clusters, ids[label == -1].tolist() + bare, step, len(views))


# ---- unsorted faces ------------------------------------------------------------------------------------------------
@dataclass
class Unsorted:
    batches: list[list[int]]    # face ids that look alike, the largest batch first, the most alike faces first
    singles: list[int]          # the ones like no other, the best quality first


PROBE = 50_000  # so many faces, evenly spread, are counted with to find out which have the most look-alikes
LEADERS = 256   # so many faces at a time are tried as the one a batch is around


def unsorted_faces(db: Database, videos: bool = False, small: bool = False,
                   should_stop: Callable[[], bool] | None = None) -> Unsorted:
    """The faces that are nobody's (without the ones marked "not a face"), look-alikes together, so that they can be
    named or marked many at a time. ``videos``, ``small``: also those in videos, and those of fewer pixels than
    config.SMALL_FACE_PX.

    Each batch is around one face, its first, and all others in it are at least config.UNSORTED_LEVEL like that one.
    Nothing is linked over several faces: a hundred thousand strangers would become one batch that way. Every face is
    in one place only. Faces without an embedding are among the singles.

    For a background thread (100,000 faces: well under a minute). ``should_stop`` is asked all the time; when it says
    yes, Cancelled is raised."""
    check = _checker(should_stop)
    check()
    ids, blobs, quality, bare = [], bytearray(), [], []
    rows = db.conn.execute("SELECT f.id, COALESCE(f.score * f.w * f.h * COALESCE(p.width * p.height, 1), 0), "
                           f"f.embedding FROM faces f JOIN photos p ON p.id=f.photo_id "
                           f"WHERE {db.unsorted_where(videos, small)} ORDER BY f.id")
    while part := rows.fetchmany(5000):
        check()
        for fid, good, blob in part:
            if blob is None:
                bare.append((good, fid))
            else:
                ids.append(fid)
                quality.append(good)
                blobs += blob
    ids, quality = np.array(ids, np.int64), np.array(quality, np.float64)
    vecs = np.frombuffer(bytes(blobs), np.float32).reshape(len(ids), -1) if len(ids) else np.empty((0, 128), np.float32)
    del blobs
    leader, how = _batches(vecs, config.UNSORTED_LEVEL, check)
    size = np.bincount(leader, minlength=len(ids))
    own = leader == np.arange(len(ids))
    how[own] = 2  # the first of its batch
    order = np.lexsort((np.arange(len(ids)), -how, leader, -size[leader]))
    order = order[size[leader[order]] > 1]
    ends = np.flatnonzero(np.diff(leader[order])) + 1
    batches = [ids[b].tolist() for b in np.split(order, ends)] if len(order) else []
    alone = np.flatnonzero(size[leader] < 2)
    singles = sorted([(-quality[n], int(ids[n])) for n in alone] + [(-good, fid) for good, fid in bare])
    return Unsorted(batches, [fid for _, fid in singles])


def _batches(vecs: np.ndarray, level: float, check: Callable[[], None]) -> tuple[np.ndarray, np.ndarray]:
    """For every row the one its batch is around (itself, when it is that one or like no other), and how alike they are.
    The rows with the most look-alikes come first, and take all of theirs that are still free; at the end each row goes
    to the one of them it is most like."""
    n = len(vecs)
    leader, how = np.arange(n), np.ones(n, np.float32)
    probe = vecs[np.linspace(0, n - 1, PROBE).astype(np.int64)] if n > PROBE else vecs
    alike = np.zeros(n, np.int64)
    step = _rows_per_block(len(probe))
    for lo in range(0, n, step):
        check()
        alike[lo:lo + step] = np.count_nonzero(vecs[lo:lo + step] @ probe.T >= level, axis=1)
    order = np.argsort(-alike, kind="stable")
    if n <= PROBE:
        order = order[alike[order] > 1]  # the others are like no one but themselves
    free = np.zeros(n, bool)
    free[order] = True
    rest = np.sort(order)          # the rows that may still be free, and their vectors
    near = vecs[rest]
    leaders = []
    at = 0
    while at < len(order):
        check()
        tried = []
        while at < len(order) and len(tried) < LEADERS:
            if free[order[at]]:
                tried.append(order[at])
            at += 1
        if not tried:
            break
        if np.count_nonzero(free[rest]) < 0.8 * len(rest):
            rest = rest[free[rest]]
            near = vecs[rest]
        linked = vecs[tried] @ near.T >= level
        for row, hits in zip(tried, linked):
            if free[row]:
                free[rest[hits]] = False
                free[row] = False
                leaders.append(row)
    leaders = np.sort(np.array(leaders, np.int64))
    if not len(leaders):
        return leader, how
    around = vecs[leaders].T
    todo = np.sort(order)
    step = _rows_per_block(len(leaders))
    for lo in range(0, len(todo), step):
        check()
        part = todo[lo:lo + step]
        sims = vecs[part] @ around
        best = sims.argmax(1)
        leader[part], how[part] = leaders[best], sims[np.arange(len(part)), best]
    leader[leaders], how[leaders] = leaders, 1
    return leader, how
