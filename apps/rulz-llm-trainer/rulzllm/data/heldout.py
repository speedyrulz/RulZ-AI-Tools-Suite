"""The held-out split: a stable pick by hash, grouped so a task (or a text document) is wholly train or held out.

    held, info = split(keys, every=8, ids=[])     # keys: (sample_id, task_id, document) per sample, in build order

The group of a sample is its RE task (`meta.task`), else its text document (a plain-text window: every window of one
document, overlap included, lands on the same side), else the sample itself. A group is held out when
`sha256(group key) % every == 0`, so the pick depends only on the group's own key: the same on every run and machine,
and adding data never moves an existing group to the other side. As in RulZ Music Trainer's automatic pick
(`rulzmusic.probes.choose_held_out`): when the hash picks no group, the group with the smallest hash is held out, and
the automatic pick never takes every group (the largest-hash one stays for training). `ids` then adds groups by
sample id, task id or document name (as the report lists it); a sample id holds out its whole task or document.
`every: 0` turns the automatic pick off.
"""
from __future__ import annotations

import hashlib


def group_key(sample_id: str, task_id: str | None, document: str | None = None) -> str:
    """The held-out group of a sample: its task when it has one, else its text document, else itself."""
    if task_id:
        return f"task:{task_id}"
    if document:
        return f"doc:{document}"
    return f"sample:{sample_id}"


def key_hash(key: str) -> int:
    """The group key's sha256 as an integer (stable across runs, machines and Python versions)."""
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest(), 16)


def auto_pick(groups: list[str], every: int) -> set[str]:
    """Groups the hash holds out (1 in `every`), with Music Trainer's two guards: at least one when the hash picks
    none, never all of them."""
    if every <= 0 or not groups:
        return set()
    unique = sorted(set(groups))
    picked = [g for g in unique if key_hash(g) % every == 0]
    if not picked:
        picked = [min(unique, key=key_hash)]
    if len(picked) >= len(unique):
        picked = sorted(picked, key=key_hash)[:-1]
    return set(picked)


def _triple(key: tuple) -> tuple[str, str | None, str | None]:
    return (key[0], key[1], key[2]) if len(key) > 2 else (key[0], key[1], None)


def split(keys: list[tuple], *, every: int, ids: list[str] | tuple[str, ...] = ()) -> tuple[set[int], dict]:
    """(indices of held-out samples, info for the report). `keys` holds (sample_id, task_id, document) per sample;
    document is the text document's name for a plain-text window, else None (a 2-tuple means no document)."""
    keys = [_triple(k) for k in keys]
    groups = [group_key(sid, task, doc) for sid, task, doc in keys]
    held_groups = auto_pick(groups, int(every))
    auto = len(held_groups)
    wanted = {str(x) for x in ids or ()}
    matched: set[str] = set()
    for (sid, task, doc), g in zip(keys, groups):
        for k in (sid, task, doc):
            if k is not None and k in wanted:
                held_groups.add(g)
                matched.add(k)
    held = {i for i, g in enumerate(groups) if g in held_groups}
    info = {
        "every": int(every),
        "groups": len(set(groups)),
        "groups_held_out": len(held_groups),
        "groups_auto": auto,  # by the automatic pick (hash, with its two guards)
        "ids": sorted(wanted),
        "ids_unmatched": sorted(wanted - matched),
        "tasks": sorted({task for i, (_, task, _) in enumerate(keys) if task and i in held}),
        "documents": sorted({doc for i, (_, task, doc) in enumerate(keys) if doc and not task and i in held}),
    }
    return held, info
