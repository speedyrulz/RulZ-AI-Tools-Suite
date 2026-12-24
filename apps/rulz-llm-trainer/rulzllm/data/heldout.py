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

Rows without a task that have the same tokens are one group, named after the first of them (`same`): a row that is in
the data twice is not trained and held out at once, and 1 in `every` texts is held out however often each is repeated.
Data without repeated rows has the split it always had. `copies` finds what is left: rows without a task that repeat a
held-out sample of a task.

`by_chat` is the other rule (data.held_out.stable), with names that do not change when a file is exported again: a
sample id holds the line number, so every new export of chats without task ids is another set of groups to `split`.
Its naming and linking decide the data of every run made with it: changing them makes those runs refuse to resume
(tests/test_data_stable_split.py pins fingerprints). A run that continues from an earlier one (start.run) names and
links its groups in the same way, and only picks among those no earlier run has seen (rulzllm.data.history.split).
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


def copies(samples: list, held: set[int], documents: list[str | None]) -> set[int]:
    """Indices of the training samples to hold out as well because a held-out conversation has the same tokens. Only
    samples without a task or document move (those stay whole on their side), whatever the held-out one has. Nothing
    moves when that would leave no training sample: rows that are all alike cannot be split."""
    texts = {samples[i].input_ids for i in held if not documents[i]}
    moved = {i for i, s in enumerate(samples)
             if i not in held and not s.task_id and not documents[i] and s.input_ids in texts}
    return moved if len(held) + len(moved) < len(samples) else set()


def _triple(key: tuple) -> tuple[str, str | None, str | None]:
    return (key[0], key[1], key[2]) if len(key) > 2 else (key[0], key[1], None)


def first_ids(samples: list, documents: list[str | None]) -> list[str]:
    """Per sample the id of the first one without a task or document that has the same tokens (else its own id)."""
    first: dict = {}
    return [s.sample_id if s.task_id or doc else first.setdefault(s.input_ids, s.sample_id)
            for s, doc in zip(samples, documents)]


def split(keys: list[tuple], *, every: int, ids: list[str] | tuple[str, ...] = (),
          same: list[str] | None = None) -> tuple[set[int], dict]:
    """(indices of held-out samples, info for the report). `keys` holds (sample_id, task_id, document) per sample;
    document is the text document's name for a plain-text window, else None (a 2-tuple means no document). `same`:
    the sample id each sample is grouped under (first_ids), default its own."""
    keys = [_triple(k) for k in keys]
    groups = [group_key(g, task, doc) for g, (_, task, doc) in zip(same or [k[0] for k in keys], keys)]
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


def chat_groups(entries: list) -> list[str]:
    """by_chat's group of every row (rows.Entry): its task, else the task of its session (a practice session has it in
    the Reverse Engineering export and not in the chat export), else its document, its chat, or what it says."""
    task_of: dict[str, str] = {}
    for e in entries:
        if e.task and e.session:
            task_of[e.session] = min(e.task, task_of.get(e.session, e.task))

    def group(e) -> str:
        task = e.task or task_of.get(e.session)
        if task or isinstance(e.at, str):
            return group_key("", task, e.at)
        return f"chat:{e.session}" if e.session else f"row:{e.content}"
    return [group(e) for e in entries]


def linked_groups(entries: list, tokens: dict) -> tuple[list[str], dict[str, str]]:
    """(chat_groups of `entries`, group -> the name of the linked groups it belongs to). Rows with the same content or a
    sample with the same tokens (two sessions cut to the same start, a page two documents share) link their groups,
    whatever they are, and so do rows of one session under two tasks; directly or through others. The name is the
    linked group with the smallest hash. `entries`: rows.Ledger.entries; `tokens`: sample id -> input_ids."""
    groups = chat_groups(entries)
    return groups, link(groups, ((e.content, ("session", e.session or e.content), *(tokens[s] for s in e.samples))
                                 for e in entries))


def link(groups: list[str], texts) -> dict[str, str]:
    """group -> the name of the linked groups it belongs to: the one of them with the smallest hash. `groups`: one per
    row; `texts`: what each of these rows holds. Groups that hold one thing alike are linked."""
    first: dict = {}  # what a row holds -> the first group that has it
    parent = {g: g for g in groups}

    def root(g: str) -> str:
        while parent[g] != g:
            parent[g] = g = parent[parent[g]]
        return g

    for g, held in zip(groups, texts):
        for text in held:
            parent[root(g)] = root(first.setdefault(text, g))
    name: dict[str, str] = {}
    for g in sorted(parent, key=key_hash):
        name.setdefault(root(g), g)
    return {g: name[root(g)] for g in parent}


def by_chat(keys: list[tuple], entries: list, tokens: dict, *, every: int, ids=()) -> tuple[set[int], dict]:
    """split() with chat_groups as the groups, where linked groups (linked_groups) are one unit: picked by its name, 1
    in `every` however many chats it holds, and always on one side. `keys`: (sample_id, task_id, document) per sample;
    `entries` holds the rows left out as repeats too, so that leaving them out moves nothing to the other side.

    As in auto_pick one unit stays for training: the one with the largest hash (not any that `ids` names). Data that is
    all one unit therefore has no automatic pick: whatever was held out would be text that is trained as well. Only
    `ids` can split a unit, when it names something in every one of them: then what it names is held out, with the
    samples that have the same tokens.
    """
    groups, unit = linked_groups(entries, tokens)
    of: dict[str, str] = {}
    for e, g in zip(entries, groups):
        of.setdefault(e.sample_id, g)
    mine = [group_key("", None, doc) if doc else of[sid] for sid, _, doc in keys]
    wanted, matched, asked = {str(x) for x in ids or ()}, set(), set()
    for key, g in zip(keys, mine):
        hit = wanted.intersection(k for k in key if k is not None)
        if hit:
            asked.add(g)
            matched |= hit
    units = set(unit.values())
    picked = auto_pick(list(units), int(every))
    named = {unit[g] for g in asked}
    if picked - named and picked | named == units:
        picked.remove(max(picked - named, key=key_hash))
    out = picked | named
    if out == units:  # (`ids` alone names them all)
        picked = set()
        texts = {tokens[k[0]] for k, g in zip(keys, mine) if g in asked}
        held = {i for i, k in enumerate(keys) if tokens[k[0]] in texts}
        held_groups = {mine[i] for i in held}
    else:
        held = {i for i, g in enumerate(mine) if unit[g] in out}
        held_groups = {g for g, u in unit.items() if u in out}
    info = {"every": int(every), "groups": len(unit), "groups_held_out": len(held_groups),
            "groups_auto": len(picked), "ids": sorted(wanted), "ids_unmatched": sorted(wanted - matched),
            "tasks": sorted({keys[i][1] for i in held if keys[i][1]}),
            "documents": sorted({keys[i][2] for i in held if keys[i][2] and not keys[i][1]}), "by_chat": True}
    known = picked | asked
    pulled = sum(1 for i in held if mine[i] not in known)
    if pulled:
        info["copies_held_out"] = pulled
    return held, info
