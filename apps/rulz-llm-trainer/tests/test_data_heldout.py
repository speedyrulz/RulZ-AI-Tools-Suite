"""rulzllm.data.heldout: stable hash pick, grouped by task, explicit ids, Music Trainer's guards."""
import hashlib


def _ref_pick(key: str, every: int) -> bool:
    """Independent reference: sha256 of the group key, 1 in `every`."""
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest(), 16) % every == 0


def _keys(n_tasks=40, per_task=3):
    return [(f"id{t:03d}{j}", f"s1-task-{t:03d}") for t in range(n_tasks) for j in range(per_task)]


def test_pick_is_the_reference_hash_and_grouped_by_task():
    from rulzllm.data import heldout

    keys = _keys()
    held, info = heldout.split(keys, every=8)
    expected = {i for i, (_, task) in enumerate(keys) if _ref_pick(f"task:{task}", 8)}
    assert expected and held == expected  # the 40 tasks give a hash pick, so no guard is involved
    for task in {t for _, t in keys}:
        sides = {i in held for i, (_, t) in enumerate(keys) if t == task}
        assert len(sides) == 1  # a task is wholly train or held out
    assert info["tasks"] == sorted({keys[i][1] for i in held}) and info["groups"] == 40
    # stable: the same again, and adding data never moves an existing task
    assert heldout.split(list(keys), every=8)[0] == held
    more = keys + [(f"new{t}", f"s2-task-{t}") for t in range(30)]
    held2, _ = heldout.split(more, every=8)
    assert {i for i in held2 if i < len(keys)} == held


def test_samples_without_task_group_alone():
    from rulzllm.data import heldout

    keys = [(f"{i:016x}", None) for i in range(200)]
    held, _ = heldout.split(keys, every=8)
    assert held == {i for i, (sid, _) in enumerate(keys) if _ref_pick(f"sample:{sid}", 8)}


def test_text_windows_group_by_document():
    """Windows of one document share a group (doc:<name>); a window id or the document name holds out all of them."""
    from rulzllm.data import heldout

    keys = [(f"w{d:02d}{w}", None, f"docs/d{d:02d}.txt") for d in range(30) for w in range(3)]
    held, info = heldout.split(keys, every=4)
    expected_docs = {f"docs/d{d:02d}.txt" for d in range(30) if _ref_pick(f"doc:docs/d{d:02d}.txt", 4)}
    assert expected_docs and held == {i for i, (_, _, doc) in enumerate(keys) if doc in expected_docs}
    assert info["documents"] == sorted(expected_docs) and info["groups"] == 30 and info["tasks"] == []
    train_doc = next(f"docs/d{d:02d}.txt" for d in range(30) if f"docs/d{d:02d}.txt" not in expected_docs)
    other_doc = next(f"docs/d{d:02d}.txt" for d in reversed(range(30)) if f"docs/d{d:02d}.txt" not in expected_docs)
    window_id = next(sid for sid, _, doc in keys if doc == train_doc)
    held2, info2 = heldout.split(keys, every=0, ids=[window_id, other_doc])
    assert held2 == {i for i, (_, _, doc) in enumerate(keys) if doc in (train_doc, other_doc)}
    assert info2["documents"] == sorted({train_doc, other_doc}) and info2["ids_unmatched"] == []
    # a task id outranks the document (not produced by the build, but the rule is fixed)
    assert heldout.group_key("s", "t1", "docs/a.txt") == "task:t1"


def test_explicit_ids_and_every_zero():
    from rulzllm.data import heldout

    keys = _keys(n_tasks=4, per_task=2)
    held, info = heldout.split(keys, every=0, ids=["id0021", "s1-task-003", "nope"])
    # a sample id holds out its whole task
    assert held == {4, 5, 6, 7}
    assert info["ids_unmatched"] == ["nope"] and info["groups_auto"] == 0
    assert heldout.split(keys, every=0)[0] == set()


def test_guards_at_least_one_never_all():
    from rulzllm.data import heldout

    # find a small set of tasks the hash does not pick at every=1000
    tasks = [f"t{i}" for i in range(5)]
    assert not any(_ref_pick(f"task:{t}", 1000) for t in tasks)
    keys = [(f"s{i}", t) for i, t in enumerate(tasks)]
    held, info = heldout.split(keys, every=1000)
    smallest = min(tasks, key=lambda t: heldout.key_hash(f"task:{t}"))
    assert [keys[i][1] for i in held] == [smallest] and info["groups_auto"] == 1
    # every=1 would pick everything: the largest-hash group stays for training
    held, _ = heldout.split(keys, every=1)
    largest = max(tasks, key=lambda t: heldout.key_hash(f"task:{t}"))
    assert len(held) == 4 and largest not in {keys[i][1] for i in held}
    # one group alone is never held out automatically
    assert heldout.split([("only", "t")], every=1)[0] == set()
