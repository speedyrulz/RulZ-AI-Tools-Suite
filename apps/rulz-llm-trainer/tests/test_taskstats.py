"""`rulzllm.taskstats` (which tasks a run was trained on, and the paired verdict), its lines on the command line and its
part of the Task scores page. No LLM Suite, no model, no GPU."""
from __future__ import annotations

import itertools
import json
import os
import random
import sys
import threading
from fractions import Fraction

import pytest

pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import ui  # noqa: E402

from rulzllm import taskscores, taskstats  # noqa: E402
from rulzllm.data import build_dataset  # noqa: E402
from rulzllm.webui import taskscores_page  # noqa: E402
from rulzllm.webui.jobs import read_json, taskscores_command  # noqa: E402
from test_webui_audit2_export import Suite, make_run  # noqa: E402
from test_webui_m4 import anyio_backend, env, simulate  # noqa: E402,F401

from conftest import make_re_sample, write_jsonl  # noqa: E402

TASKS = [f"s1-keygen-{i:03d}" for i in range(12)]


# ------------------------------------------------------------------------------------------------ the test itself
def brute_force(differences):
    nonzero = [d for d in differences if d]
    observed = abs(sum(differences))
    sums = [sum(s * d for s, d in zip(signs, nonzero))
            for signs in itertools.product((1, -1), repeat=len(nonzero))]
    return sum(abs(x) >= observed for x in sums), len(sums)


def test_the_counts_match_every_sign_assignment_of_random_small_cases():
    rng = random.Random(7)
    for _ in range(400):
        differences = [rng.randint(-4, 4) for _ in range(rng.randint(0, 10))]
        assert taskstats.sign_flip_counts(differences) == brute_force(differences), differences


def pairs_of(differences, tries=1):
    """Pairs rows with `tries` tries per task, of which the adapter wins d (or loses -d)."""
    rows = []
    for i, d in enumerate(differences):
        for n in range(tries):
            base, adapter = ("wrong", "solved") if n < d else ("solved", "wrong") if n < -d else ("wrong", "wrong")
            rows.append({"taskId": f"t{i:03d}", "attempt": n + 1, "base": base, "adapter": adapter})
    return rows


def known(train=(), held_out=()):
    return taskstats.TrainingTasks("cache", frozenset(train), frozenset(held_out))


@pytest.mark.parametrize("differences,word", [
    ([1] * 5, taskstats.CLOSE), ([1] * 6, taskstats.BETTER), ([-1] * 6, taskstats.WORSE), ([0] * 9, taskstats.CLOSE),
    ([1, -1] * 6, taskstats.CLOSE), ([2, 1, 1, 2, 1, 1, 0, 0], taskstats.BETTER)])
def test_the_verdict(differences, word):
    verdict = taskstats.assess(pairs_of(differences, tries=2), known())["verdict"]
    assert verdict["word"] == word and verdict["tasks"] == len(differences)


def test_tries_of_one_task_count_as_one_task():
    result = taskstats.assess(pairs_of([10], tries=10), known())
    assert result["verdict"]["word"] == taskstats.CLOSE and result["verdict"]["p"] == 1.0
    assert "at least 6 tasks" in " ".join(taskstats.note_lines(result))


def test_the_groups_the_warning_and_the_basis():
    rows = pairs_of([1] * 6 + [-1, -1, 0])
    training = known(train=["t006", "t007", "other"], held_out=["t008"])
    result = taskstats.assess(rows, training)
    assert result["basis"] == "never" and result["basis_count"] == 6 and result["verdict"]["word"] == taskstats.BETTER
    groups = {g["key"]: (g["tasks"], g["base"], g["adapter"]) for g in result["groups"]}
    assert groups == {"never": (6, [0, 6], [6, 6]), "held_out": (1, [0, 1], [0, 1]), "trained": (2, [2, 2], [0, 2])}
    assert taskstats.warning_line(result) == "2 of 9 tasks were in this run's training data."
    assert "Judged on the tasks never in the data." in taskstats.note_lines(result)


def test_all_tasks_are_judged_when_none_is_new_or_nothing_is_known():
    rows = pairs_of([1] * 6)
    seen = taskstats.assess(rows, known(train=[f"t{i:03d}" for i in range(6)]))
    assert seen["basis"] == "all" and seen["verdict"]["word"] == taskstats.BETTER
    assert "every one of them was in the run's data" in " ".join(taskstats.note_lines(seen))
    unknown = taskstats.assess(rows, taskstats.TrainingTasks("unknown", reason="the run folder is gone"))
    assert unknown["basis"] == "all" and unknown["groups"] is None and taskstats.warning_line(unknown) is None
    assert "could not be checked, because the run folder is gone" in " ".join(taskstats.note_lines(unknown))


def test_old_or_odd_pairs_still_read():
    assert taskstats.assess(None, known()) is None and taskstats.assess([], known()) is None
    assert taskstats.assess(["x", {}, {"taskId": "a", "outcome": "unpaired"}], known()) is None
    only_outcome = [{"taskId": f"t{i}", "outcome": "adapter_only"} for i in range(6)]
    assert taskstats.assess(only_outcome, known())["verdict"]["word"] == taskstats.BETTER
    one_arm = taskstats.assess([{"taskId": "a", "base": "solved", "adapter": "error"}], known())
    assert one_arm["verdict"]["tasks"] == 0 and "no task has a try" in taskstats.verdict_line(one_arm)


# ------------------------------------------------------------------------------------------------ the training ids
def make_data(tmp_path, tokenizer, job, tasks=TASKS):
    """A run folder with config.yaml, a data cache of its data and the fingerprint in status.json."""
    source = write_jsonl(tmp_path / "train.jsonl", [make_re_sample(t, turns=2) for t in tasks])
    data = {"sources": [{"path": str(source), "kind": "auto"}], "max_tokens": 4096, "held_out": {"every": 3}}
    job.mkdir(parents=True, exist_ok=True)
    (job / "config.yaml").write_text(json.dumps({"name": job.name, "data": data}), encoding="utf-8")
    build = build_dataset(data, tokenizer, max_tokens=4096, cache_dir=job / "data_cache")
    (job / "status.json").write_text(json.dumps({"data": {"fingerprint": build.fingerprint}}), encoding="utf-8")
    return build, source


def files_of(folder):
    return {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def test_the_ids_come_from_the_cache_entry_of_the_runs_data_only(tmp_path, tiny_tokenizer):
    job = tmp_path / "run"
    build, source = make_data(tmp_path, tiny_tokenizer, job)
    fingerprint = (job / "status.json").read_text(encoding="utf-8")
    make_data(tmp_path, tiny_tokenizer, job, tasks=["s1-other-001", "s1-other-002"])  # a second, newer entry
    (job / "status.json").write_text(fingerprint, encoding="utf-8")
    source.unlink()  # the cache alone answers
    before = files_of(job)
    found = taskstats.training_tasks(job)
    assert found.source == "cache" and not found.approximate
    assert found.train == {s.task_id for s in build.train} and found.held_out == {s.task_id for s in build.held_out}
    assert found.held_out and found.train | found.held_out == set(TASKS)
    assert files_of(job) == before  # nothing written into the run folder
    # without status.json the newest checkpoint's state says which data it was
    (job / "status.json").unlink()
    for step, fp in ((2, "old"), (10, build.fingerprint)):
        folder = job / "checkpoints" / f"step-{step}"
        folder.mkdir(parents=True)
        (folder / "trainer_state.json").write_text(json.dumps({"data_fingerprint": fp}), encoding="utf-8")
    assert taskstats.training_tasks(job) == found


@pytest.mark.parametrize("damage", ["fingerprint", "bytes", "gone"])
def test_without_a_matching_cache_the_data_files_are_read_and_marked_approximate(tmp_path, tiny_tokenizer, damage):
    job = tmp_path / "run"
    build, _source = make_data(tmp_path, tiny_tokenizer, job)
    entry = next((job / "data_cache").glob("*.json"))
    if damage == "fingerprint":
        (job / "status.json").write_text(json.dumps({"data": {"fingerprint": "another"}}), encoding="utf-8")
    elif damage == "bytes":
        entry.write_text(entry.read_text(encoding="utf-8").replace("s1-keygen-000", "s1-keygen-999"), encoding="utf-8")
    else:
        entry.unlink()
    found = taskstats.training_tasks(job)
    assert found.source == "sources" and found.approximate
    assert found.train == set(TASKS) and not found.held_out
    assert build.held_out  # the split is not known from the files


def test_the_data_files_give_ids_that_auto_detection_missed(tmp_path, tiny_tokenizer):
    plain = [{"messages": [{"role": "user", "content": f"hi {i}"}, {"role": "assistant", "content": "yes"}]}
             for i in range(60)]
    source = write_jsonl(tmp_path / "late.jsonl", plain + [make_re_sample("s1-late-001")])
    job = tmp_path / "run"
    job.mkdir()
    data = {"sources": [{"path": str(source)}], "max_tokens": 4096}
    (job / "config.yaml").write_text(json.dumps({"data": data}), encoding="utf-8")
    build = build_dataset(data, tiny_tokenizer, max_tokens=4096, cache_dir=job / "data_cache")
    (job / "status.json").write_text(json.dumps({"data": {"fingerprint": build.fingerprint}}), encoding="utf-8")
    found = taskstats.training_tasks(job)
    assert found.source == "sources" and found.train == {"s1-late-001"} and found.untagged == 60


def mixed_run(tmp_path, tokenizer):
    """A run on an RE file and on one whose RE rows come so late that auto-detection takes it for plain chat."""
    plain = [{"messages": [{"role": "user", "content": f"hi {i}"}, {"role": "assistant", "content": "yes"}]}
             for i in range(60)]
    first = write_jsonl(tmp_path / "a.jsonl", [make_re_sample(t) for t in TASKS])
    late = write_jsonl(tmp_path / "b.jsonl", plain + [make_re_sample(f"s1-late-{i:03d}") for i in range(8)])
    job = tmp_path / "run"
    job.mkdir()
    data = {"sources": [{"path": str(first)}, {"path": str(late)}], "max_tokens": 4096, "held_out": {"every": 3}}
    (job / "config.yaml").write_text(json.dumps({"data": data}), encoding="utf-8")
    build = build_dataset(data, tokenizer, max_tokens=4096, cache_dir=job / "data_cache")
    (job / "status.json").write_text(json.dumps({"data": {"fingerprint": build.fingerprint}}), encoding="utf-8")
    return job, late


LATE = [{"taskId": f"s1-late-{i:03d}", "attempt": 1, "base": "wrong", "adapter": "solved"} for i in range(8)]


def test_ids_the_cache_lacks_are_added_from_the_data_files(tmp_path, tiny_tokenizer):
    job, _late = mixed_run(tmp_path, tiny_tokenizer)
    found = taskstats.training_tasks(job)
    assert found.source == "cache" and not found.doubt and found.held_out
    assert {r["taskId"] for r in LATE} <= found.train and found.train | found.held_out >= set(TASKS)
    result = taskstats.assess(LATE, found)
    assert result["trained_tasks"] == 8 and result["basis"] == "all"


@pytest.mark.parametrize("change", ["gone", "rewritten"])
def test_a_missing_or_changed_data_file_never_makes_a_task_new(tmp_path, tiny_tokenizer, change):
    job, late = mixed_run(tmp_path, tiny_tokenizer)
    if change == "gone":
        late.unlink()
    else:
        write_jsonl(late, [{"messages": [{"role": "user", "content": "hi"}]}])
        later = (job / "config.yaml").stat().st_mtime + 60
        os.utime(late, (later, later))
    result = taskstats.assess(LATE, taskstats.training_tasks(job))
    text = " ".join(taskstats.report_lines(result))
    assert result["basis"] == "all" and "may still have been trained on" in text
    assert "Never in the data" not in text and "never in the data" not in text


def test_a_newer_export_under_the_same_name_gives_doubt_without_a_cache(tmp_path, tiny_tokenizer):
    job = tmp_path / "run"
    _build, source = make_data(tmp_path, tiny_tokenizer, job)
    next((job / "data_cache").glob("*.json")).unlink()
    write_jsonl(source, [make_re_sample("s1-new-001")])
    later = (job / "config.yaml").stat().st_mtime + 60
    os.utime(source, (later, later))
    found = taskstats.training_tasks(job)
    assert found.approximate and "changed after the run started" in found.doubt
    assert taskstats.assess(LATE, found)["basis"] == "all"


def continued(tmp_path, tokenizer, tasks, *, trained=("s1-old-001",), held_out=("s1-old-002",), unknown=False,
              no_task=0):
    """A run on `tasks` that continues from one that trained and held out these."""
    from rulzllm import starting
    from rulzllm.data.history import History

    job = tmp_path / "run"
    build, source = make_data(tmp_path, tokenizer, job, tasks=tasks)
    raw = json.loads((job / "config.yaml").read_text(encoding="utf-8"))
    (job / "config.yaml").write_text(json.dumps({**raw, "start": {"run": "D:/out/run-a", "step": 2}}), encoding="utf-8")
    h = History(runs=[{"name": "run-a", "step": 2, "how": "rows", "rows": 2, "tokens": True, "no_task": no_task}],
                unknown=unknown)
    for side, names in (("trained", trained), ("held_out", held_out)):
        for name in names:
            h.add(side, task=name)
    starting.store(job, starting.Start({"format": starting.FORMAT}, {}, h, {starting.LORA_CONFIG: b"{}"}))
    return job, build, source


def test_tasks_only_an_earlier_run_had_are_not_new(tmp_path, tiny_tokenizer):
    own = sorted(TASKS)
    job, build, _ = continued(tmp_path, tiny_tokenizer, own, held_out=["s1-old-002", own[0]])
    before = files_of(job)
    found = taskstats.training_tasks(job)
    assert files_of(job) == before and found.source == "cache" and not found.doubt
    train = {s.task_id for s in build.train} | {"s1-old-001"}
    assert found.train == train and found.held_out == (set(own) | {"s1-old-002"}) - train
    result = taskstats.assess([{"taskId": t, "attempt": 1, "base": "wrong", "adapter": "solved"}
                               for t in ("s1-old-001", "s1-old-002", "s1-new-001")], found)
    assert [g["tasks"] for g in result["groups"]] == [1, 1, 1] and result["basis"] == "never"
    assert "without a task id" not in " ".join(taskstats.report_lines(result))


def test_a_run_whose_own_data_names_no_task_still_knows_the_earlier_ones(tmp_path, tiny_tokenizer):
    job, _, source = continued(tmp_path, tiny_tokenizer, TASKS, no_task=3)
    write_jsonl(source, [{"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yes"}]}])
    next((job / "data_cache").glob("*.json")).unlink()
    found = taskstats.training_tasks(job)
    assert found.train == {"s1-old-001"} and found.held_out == {"s1-old-002"} and found.untagged == 1
    text = " ".join(taskstats.report_lines(taskstats.assess(LATE, found)))
    assert "also trained rows without a task id" in text


@pytest.mark.parametrize("why", ["unknown", "damaged", "gone"])
def test_an_unknown_history_gives_doubt(tmp_path, tiny_tokenizer, why):
    job, build, _ = continued(tmp_path, tiny_tokenizer, TASKS, unknown=why == "unknown")
    if why != "unknown":
        assert not taskstats.training_tasks(job).doubt
        path = job / "start" / "history.json"
        path.write_bytes(b"{}") if why == "damaged" else path.unlink()
    found = taskstats.training_tasks(job)
    assert found.doubt == "the run continues from an earlier one whose training data is not known"
    assert {s.task_id for s in build.train} <= found.train
    result = taskstats.assess(LATE, found)
    assert result["basis"] == "all" and "Never in the data" not in " ".join(taskstats.report_lines(result))
    # a `start` folder in a run that does not continue from one means nothing
    raw = json.loads((job / "config.yaml").read_text(encoding="utf-8"))
    del raw["start"]
    (job / "config.yaml").write_text(json.dumps(raw), encoding="utf-8")
    os.utime(job / "config.yaml", (1e9, 1e9))
    assert not taskstats.training_tasks(job).doubt and "s1-old-001" not in taskstats.training_tasks(job).train


def test_unknown_says_why_and_the_answer_is_kept(tmp_path, monkeypatch):
    assert "run folder is gone" in taskstats.training_tasks(tmp_path / "none").reason
    job = tmp_path / "run"
    job.mkdir()
    assert "config.yaml" in taskstats.training_tasks(job).reason
    source = tmp_path / "chat.jsonl"
    (job / "config.yaml").write_text(json.dumps({"data": {"sources": [str(source)]}}), encoding="utf-8")
    assert "is gone" in taskstats.training_tasks(job).reason
    write_jsonl(source, [{"messages": [{"role": "user", "content": "hi"}]}])
    assert "no task ids" in taskstats.training_tasks(job).reason  # a file put back is looked at again
    monkeypatch.setattr(taskstats, "_from_sources", lambda j: pytest.fail("read twice"))
    assert "no task ids" in taskstats.training_tasks(job).reason
    monkeypatch.setattr(taskstats, "_run_fingerprint", lambda j: 1 / 0)
    assert "ZeroDivisionError" in taskstats.training_tasks(job).reason  # never raises


# ------------------------------------------------------------------------------------------------ the command line
def test_the_command_line_logs_the_reading_and_keeps_its_exit_code(tmp_path, monkeypatch, capsys):
    doc = {"comparable": True, "pairs": {"tasks": pairs_of([1] * 6)}}
    monkeypatch.setattr(taskscores, "run_taskscores", lambda *a, **k: doc)
    argv = [str(tmp_path), "--model", "m", "--adapter", "a"]
    assert taskscores.main(argv) == 0
    out = capsys.readouterr().out
    assert "Verdict: better with the adapter." in out and "could not be checked" in out

    def interrupted(job):
        raise KeyboardInterrupt

    monkeypatch.setattr(taskstats, "training_tasks", interrupted)
    assert taskscores.main(argv) == 0 and "were not checked" in capsys.readouterr().out
    assert taskscores.main([*argv, "--no-verdict"]) == 0 and capsys.readouterr().out == ""
    assert "--no-verdict" in taskscores_command(tmp_path, "a", "m")  # the page works the verdict out itself
    doc["comparable"] = False
    assert taskscores.main(argv) == 0 and capsys.readouterr().out == ""


# ------------------------------------------------------------------------------------------------ the page
def write_comparison(run, rows, **changes):
    folder = run / "taskscores"
    folder.mkdir(exist_ok=True)
    arm = {"id": "r", "status": "done", "summary": {"solved": 1, "scored": 9, "rate": 1 / 9}}
    doc = {"id": "scores-1", "status": "done", "phase": "done", "comparable": True, "updated": 1.0,
           "base": arm, "adapter": arm, "pairs": {"paired": len(rows), "tasks": rows}, **changes}
    (folder / "scores-1.json").write_text(json.dumps(doc), encoding="utf-8")
    return folder / "scores-1.json"


@pytest.fixture
def keep_modules():
    """NiceGUI's user_simulation drops the rulzllm package from sys.modules on exit (see test_webui_audit.py), and this
    file runs before the trainer's tests: they are to find the modules they imported, so put them back."""
    saved = {name: module for name, module in sys.modules.items() if name == "rulzllm" or name.startswith("rulzllm.")}
    yield
    sys.modules.update(saved)


@pytest.mark.anyio
@pytest.mark.usefixtures("keep_modules")
async def test_the_page_shows_that_it_is_checking_and_then_the_groups_and_the_verdict(env):  # noqa: F811
    run = make_run(env)
    file = write_comparison(run, pairs_of([1] * 6 + [1, 0]))
    env["mp"].setattr(taskscores_page, "get_suite_client", Suite)
    release, calls = threading.Event(), []

    def slow(job_dir):
        calls.append(job_dir)
        release.wait(20)
        return known(train=["t006"], held_out=["t007"])

    env["mp"].setattr(taskstats, "training_tasks", slow)
    async with simulate() as user:
        try:
            await user.open("/compare")
            user.find(kind=ui.tab, content="Task scores").click()
            await user.should_see("Checking which tasks this run was trained on", retries=50)
        finally:
            release.set()
        await user.should_see("1 of 8 tasks were in this run's training data.", retries=50)
        await user.should_see("Held out (used to follow the run)")
        await user.should_see("Verdict: better with the adapter. Of 6 tasks")
        await user.should_see("Judged on the tasks never in the data.")
    assert calls and read_json(file)["pairs"]["paired"] == 8  # the file stays as it was


@pytest.mark.anyio
@pytest.mark.usefixtures("keep_modules")
async def test_the_page_gives_no_verdict_while_running_and_renders_an_old_file(env):  # noqa: F811
    run = make_run(env)
    write_comparison(run, pairs_of([1] * 6), status="running", phase="adapter", comparable=None)
    env["mp"].setattr(taskscores_page, "get_suite_client", Suite)
    env["mp"].setattr(taskstats, "training_tasks", lambda job: pytest.fail("nothing to judge yet"))
    async with simulate() as user:
        await user.open("/compare")
        user.find(kind=ui.tab, content="Task scores").click()
        await user.should_see("In progress:", retries=50)
        await user.should_not_see("Verdict:")
        env["mp"].setattr(taskstats, "training_tasks",
                          lambda job: taskstats.TrainingTasks("unknown", reason="the data file is gone"))
        write_comparison(run, [{"taskId": f"t{i}", "outcome": "base_only"} for i in range(6)], updated=2.0)
        await user.should_see("Verdict: worse with the adapter.", retries=80)
        await user.should_see("could not be checked, because the data file is gone")


# ------------------------------------------------------------------------------------------------ several variants
@pytest.mark.parametrize("m", range(1, 7))
def test_the_bar_of_m_variants_matches_every_sign_assignment(m):
    def passes(differences):
        hits, assignments = brute_force(differences)
        return sum(differences) != 0 and Fraction(hits, assignments) < Fraction(1, 20 * m)

    smallest = next(n for n in itertools.count(1) if passes([1] * n))
    assert taskstats.min_differing(m) == smallest
    rng = random.Random(m)
    cases = [[1] * n for n in range(1, 11)] + [[-1] * smallest, [1] * (smallest - 1) + [0] * 3]
    cases += [[rng.choice((-1, 0, 1, 1, 2, 3)) for _ in range(rng.randint(5, 11))] for _ in range(120)]
    words = set()
    for differences in cases:
        result = taskstats.assess(pairs_of(differences, tries=3), known(), m)
        word = result["verdict"]["word"]
        assert (word != taskstats.CLOSE) == passes(differences), differences
        words.add(word)
        if word == taskstats.CLOSE:
            assert f"at least {smallest} tasks" in " ".join(taskstats.note_lines(result))
        assert ("variants were compared" in " ".join(taskstats.note_lines(result))) == (m > 1)
    assert words == {taskstats.CLOSE, taskstats.BETTER, taskstats.WORSE}


def test_m_counts_the_comparable_variants():
    assert [taskstats.min_differing(m) for m in range(1, 7)] == [6, 7, 7, 8, 8, 8]
    variants = [{"comparable": True}, {"comparable": False}, {"comparable": None}, {"comparable": True}, "odd"]
    assert taskstats.compared(variants) == 2
    assert taskstats.compared([]) == taskstats.compared(None) == 1
    rows = pairs_of([1] * 6)
    assert taskstats.assess(rows, known()) == taskstats.assess(rows, known(), 1)
    assert "0.05 / 3 = 0.0167" in taskstats.stricter_line(3) and taskstats.stricter_line(1) is None
