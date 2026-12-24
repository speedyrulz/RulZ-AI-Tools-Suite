"""Task scores with several variants (adapters or strengths) against one base run: the command line with the fake LLM
Suite of test_suite_client, and the page. No LLM Suite, no model, no GPU."""
from __future__ import annotations

import asyncio
import json
import sys

import pytest

pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import ui  # noqa: E402

from rulzllm import suite, taskscores, taskstats  # noqa: E402
from rulzllm.webui import jobs, taskscores_page  # noqa: E402
from rulzllm.webui.jobs import read_json, taskscores_command  # noqa: E402
from test_suite_client import client_for, fake, job, no_real_suite_settings  # noqa: E402,F401  (fixtures)
from test_taskstats import keep_modules, pairs_of  # noqa: E402,F401
from test_webui_audit2_export import Suite, make_run, wait_for  # noqa: E402
from test_webui_m4 import anyio_backend, env, simulate  # noqa: E402,F401

A, B, C = "run-step1-lora-f32", "run-step2-lora-f32", "run-step3-lora-f32"


@pytest.fixture
def three(fake):  # noqa: F811
    """The fake LLM Suite with three adapter files."""
    fake.adapters = [{"id": f"lora/{n}.gguf", "name": n, "size_bytes": 5} for n in (A, B, C)]
    return fake


def scores(fake, job, adapter=(A, B, C), **kw):  # noqa: F811
    log: list[str] = []
    args = {"model": "qwen3-8b", "adapter": list(adapter), "set_id": "fresh-1", "poll": 0.001, "log": log.append,
            "out": job / "out.json", **kw}
    args.setdefault("client", client_for(fake))
    return taskscores.run_taskscores(job, **args), log


def saved(job) -> dict:  # noqa: F811
    return json.loads((job / "out.json").read_text(encoding="utf-8"))


def batches(fake) -> list[list[tuple[str, float]]]:  # noqa: F811
    return [[(a["name"], a["scale"]) for a in d["adapters"]] for m, p, d in fake.calls
            if (m, p) == ("POST", "/v1/re/batches")]


def statuses(doc: dict) -> list[str]:
    return [v["status"] for v in doc["variants"]]


def stopped_view(fake, run_id, reason=None):  # noqa: F811
    """Make LLM Suite end run `run_id` as stopped, with or without a reason of its own."""
    view = fake.view

    def changed(b):
        out = view(b)
        if b["id"] == run_id and out["status"] == "done":
            out["status"] = "stopped"
            if reason:
                out["stopReason"] = reason
        return out

    fake.view = changed


# ------------------------------------------------------------------------------------------------ the runs and the file
def test_the_base_runs_once_and_then_every_variant(three, job):  # noqa: F811
    seen = []
    three.on_get_batch = lambda bid, n: seen.append((bid, saved(job)))
    doc, _log = scores(three, job)
    assert batches(three) == [[], [(A, 1.0)], [(B, 1.0)], [(C, 1.0)]]
    assert saved(job) == json.loads(json.dumps(doc)) and doc["status"] == "done" and doc["phase"] == "done"
    assert statuses(doc) == ["done"] * 3 and [v["adapter_name"] for v in doc["variants"]] == [A, B, C]
    assert [v["adapter"]["id"] for v in doc["variants"]] == ["run2", "run3", "run4"] and doc["base"]["id"] == "run1"
    for v in doc["variants"]:
        assert v["comparable"] is True and v["refusal_reason"] is None and v["error"] is None
        assert v["pairs"]["paired"] == 4 and v["label"] == f"{v['adapter_name']} (strength 1)"
    # the old fields hold the first variant's
    first = doc["variants"][0]
    assert doc["adapter_name"] == A and doc["adapter"] == first["adapter"] and doc["pairs"] == first["pairs"]
    assert doc["comparable"] is True and doc["refusal_reason"] is None and doc["active_batch_id"] is None
    labels = [d["label"] for m, p, d in three.calls if (m, p) == ("POST", "/v1/re/batches")]
    assert len(set(labels)) == 4
    # followable: while the second variant ran the first was done, the third waiting and nothing was concluded on top
    during = next(d for bid, d in seen if bid == "run3")
    assert statuses(during) == ["done", "running", "waiting"] and during["comparable"] is None
    assert during["active_batch_id"] == "run3" and during["phase"] == "adapter"
    assert not (job / "out.stop").exists() and not list(job.glob("*.part"))


def test_strengths_one_for_all_or_one_each(three, job):  # noqa: F811
    scores(three, job, adapter=[A, B], scale=0.5)
    assert batches(three) == [[], [(A, 0.5)], [(B, 0.5)]]
    three.calls.clear()
    doc, _log = scores(three, job, adapter=[A, A, str(job / f"{A}.gguf")], scale=[1, 0.5, -0.25])
    assert batches(three) == [[], [(A, 1)], [(A, 0.5)], [(A, -0.25)]]
    assert [v["label"] for v in doc["variants"]] == [f"{A} (strength {x})" for x in ("1", "0.5", "-0.25")]


@pytest.mark.parametrize("kw,text", [
    ({"adapter": [A, B, C], "scale": [1, 2]}, "once per --adapter"),
    ({"adapter": [A], "scale": [1, 2]}, "once per --adapter"),
    ({"adapter": [A, B], "scale": [1, 0]}, "other than 0"),
    ({"adapter": [A, B], "scale": [1, 9]}, "other than 0"),
    ({"adapter": []}, "1 to 6 adapters"),
    ({"adapter": [A] * 7, "scale": [1, 2, 3, 4, 0.5, 0.25, 0.1]}, "1 to 6 adapters"),
])
def test_a_list_that_cannot_be_run_is_refused_before_anything(three, job, kw, text):  # noqa: F811
    with pytest.raises(taskscores.TaskScoresError, match=text) as e:
        scores(three, job, **kw)
    assert e.value.code == 1 and three.calls == []


def test_six_variants_are_allowed(three, job):  # noqa: F811
    doc, _log = scores(three, job, adapter=[A] * 6, scale=[1, 2, 3, 4, 0.5, 0.25])
    assert len(doc["variants"]) == taskscores.MAX_VARIANTS == 6 and len(batches(three)) == 7


@pytest.mark.parametrize("second", [A, A.upper(), "E:/x/" + A + ".gguf"])
def test_the_same_adapter_at_the_same_strength_is_refused(three, job, second):  # noqa: F811
    with pytest.raises(taskscores.TaskScoresError, match=f"{A} at strength 1 is asked for twice") as e:
        scores(three, job, adapter=[A, B, second])
    assert e.value.code == 1 and batches(three) == [] and saved(job)["status"] == "error"


def test_two_different_files_cannot_be_one_adapter_of_llm_suite(three, job):  # noqa: F811
    for folder, content in (("one", b"11111"), ("two", b"22222")):
        (job / folder).mkdir()
        (job / folder / f"{A}.gguf").write_bytes(content)
    paths = [str(job / f / f"{A}.gguf") for f in ("one", "two")]
    with pytest.raises(taskscores.TaskScoresError, match="differ, but both would be"):
        scores(three, job, adapter=paths, scale=[1, 0.5])
    assert batches(three) == []


def test_every_problem_of_the_list_is_in_one_message_and_nothing_starts(three, job):  # noqa: F811
    with pytest.raises(taskscores.TaskScoresError) as e:
        scores(three, job, adapter=[A, "nope", B, "gone", B])
    text = str(e.value)
    assert e.value.code == 3 and "'nope'" in text and "'gone'" in text and f"{B} at strength 1" in text
    assert batches(three) == [] and saved(job)["error"] == text and "variants" not in saved(job)


def test_one_variant_writes_the_file_as_before(three, job):  # noqa: F811
    doc, _log = scores(three, job, adapter=[A])
    assert "variants" not in doc and doc["status"] == "done" and doc["adapter_name"] == A
    old = doc.keys()
    single, _log = taskscores.run_taskscores(job, model="qwen3-8b", adapter=A, set_id="fresh-1", poll=0.001,
                                             client=client_for(three), log=lambda t: None), None
    assert single.keys() == old


def test_a_variant_that_ends_unfinished_is_recorded_and_the_next_goes_on(three, job):  # noqa: F811
    three.stop_reason_for["run3"] = "The spending limit is used up."
    # LLM Suite says "stopping" while the last tries of such a run finish: that is not somebody pressing Stop
    view = three.view
    three.view = lambda b: {**view(b), "stopping": "after" if b["id"] == "run3" and b["polls"] == 1 else None}
    with pytest.raises(taskscores.TaskScoresError, match=f"1 of 3 variants did not finish: {B}") as e:
        scores(three, job)
    assert e.value.code == 5 and len(batches(three)) == 4
    doc = saved(job)
    assert doc["status"] == "stopped" and doc["phase"] == "done" and statuses(doc) == ["done", "failed", "done"]
    bad = doc["variants"][1]
    assert "spending limit" in bad["error"] and bad["comparable"] is None and bad["adapter"]["status"] == "stopped"
    assert [doc["variants"][i]["comparable"] for i in (0, 2)] == [True, True] and doc["comparable"] is None
    assert e.value.doc["variants"][2]["status"] == "done" and doc["active_batch_id"] is None


@pytest.mark.parametrize("status,message", [(500, "the server fell over"), (409, "A batch run is already running.")])
def test_a_variant_llm_suite_cannot_start_is_recorded_and_the_next_goes_on(three, job, status, message):  # noqa: F811
    client = client_for(three)
    real = client.request

    def request(method, path, body=None, **kw):
        if method == "POST" and body and [a["name"] for a in body.get("adapters") or []] == [B]:
            raise suite.SuiteError(message, status)
        return real(method, path, body, **kw)

    client.request = request  # type: ignore[method-assign]
    with pytest.raises(taskscores.TaskScoresError, match="1 of 3") as e:
        scores(three, job, client=client)
    doc = saved(job)
    assert e.value.code == 5 and statuses(doc) == ["done", "failed", "done"] and len(batches(three)) == 3
    assert doc["variants"][1]["error"].startswith("LLM Suite could not start this run:")
    assert doc["variants"][1]["adapter"] is None


def test_a_connection_that_breaks_at_a_start_ends_the_job(three, job):  # noqa: F811
    """LLM Suite quit while it loaded the model: gone, not a refusal of this one variant."""
    cli = client_for(three)
    start = cli.start_batch

    def breaks(label, set_id, model, adapters, options):
        if adapters and adapters[0]["name"] == B:
            raise suite.SuiteError("LLM Suite closed the connection.")
        return start(label, set_id, model, adapters, options)

    cli.start_batch = breaks
    with pytest.raises(taskscores.TaskScoresError, match="closed the connection"):
        scores(three, job, client=cli)
    doc = saved(job)
    assert doc["status"] == "failed" and statuses(doc) == ["done", "failed", "stopped"]
    assert batches(three) == [[], [(A, 1.0)]]


@pytest.mark.parametrize("how", ["stopped", "cannot start"])
def test_when_the_base_fails_nothing_else_runs(three, job, how):  # noqa: F811
    if how == "stopped":
        three.stop_reason_for["run1"] = "The spending limit is used up."
    else:
        three.busy_on_post = True
    with pytest.raises(taskscores.TaskScoresError) as e:
        scores(three, job)
    assert e.value.code == (5 if how == "stopped" else 4) and len(batches(three)) == 1
    doc = saved(job)
    assert statuses(doc) == ["stopped"] * 3 and all("Not started" in v["error"] for v in doc["variants"])


@pytest.mark.parametrize("seen", ["the marker", "in a poll"])
def test_a_stop_in_the_last_try_of_a_variant_starts_no_further_run(three, job, seen):  # noqa: F811
    """LLM Suite ends such a run as `done`: it is judged, and nothing follows."""
    three.polls = 3
    if seen == "the marker":
        three.on_get_batch = lambda bid, n: (job / "out.stop").touch() if (bid, n) == ("run2", 2) else None
    else:
        view = three.view
        three.view = lambda b: {**view(b), "stopping": "after" if b["id"] == "run2" and b["polls"] == 2 else None}
    with pytest.raises(taskscores.TaskScoresError, match="remaining variants were not started") as e:
        scores(three, job)
    assert e.value.code == 5 and three.order == ["run1", "run2"]
    doc = saved(job)
    assert doc["status"] == "stopped" and statuses(doc) == ["done", "stopped", "stopped"]
    assert doc["variants"][0]["comparable"] is True and not (job / "out.stop").exists()


@pytest.mark.parametrize("how", ["the marker", "in LLM Suite"])
def test_a_stopped_variant_ends_the_job(three, job, how):  # noqa: F811
    """Stopped by somebody (Stop on the page, or in LLM Suite, which records no reason), not by a problem of its own."""
    stopped_view(three, "run3")
    if how == "the marker":
        three.on_get_batch = lambda bid, n: (job / "out.stop").touch() if bid == "run3" else None
    with pytest.raises(taskscores.TaskScoresError, match="Stopped during") as e:
        scores(three, job)
    doc = saved(job)
    assert e.value.code == 5 and three.order == ["run1", "run2", "run3"]
    assert statuses(doc) == ["done", "stopped", "stopped"] and doc["variants"][1]["adapter"]["status"] == "stopped"


def test_a_stop_pressed_while_llm_suite_loads_the_model_stops_that_run(three, job):  # noqa: F811
    client = client_for(three)
    real = client.request

    def request(method, path, body=None, **kw):
        out = real(method, path, body, **kw)
        if (method, path) == ("POST", "/v1/re/batches") and len(three.order) == 2:
            (job / "out.stop").touch()
        return out

    client.request = request  # type: ignore[method-assign]
    with pytest.raises(taskscores.TaskScoresError):
        scores(three, job, client=client)
    assert three.batches["run2"]["stopped"] == "after" and three.order == ["run1", "run2"]


@pytest.mark.parametrize("problem,code,status,second", [
    (KeyboardInterrupt(), 5, "stopped", "stopped"),
    (suite.SuiteNotRunning("LLM Suite is not running."), 2, "failed", "failed"),
    (suite.SuiteTimeout("The run run3 did not finish in time."), 1, "failed", "failed"),
])
def test_what_ends_the_job_keeps_the_finished_variants(three, job, problem, code, status, second):  # noqa: F811
    client = client_for(three)
    real = client.wait_batch

    def wait(ident, **kw):
        if ident == "run3":
            raise problem
        return real(ident, **kw)

    client.wait_batch = wait  # type: ignore[method-assign]
    with pytest.raises(taskscores.TaskScoresError) as e:
        scores(three, job, client=client)
    doc = saved(job)
    assert e.value.code == code and doc["status"] == status and three.order == ["run1", "run2", "run3"]
    assert statuses(doc) == ["done", second, "stopped"] and doc["active_batch_id"] is None
    assert doc["variants"][0]["comparable"] is True and doc["variants"][0]["pairs"]["paired"] == 4
    assert three.batches["run3"]["stopped"] == "now"


# ------------------------------------------------------------------------------------------------ the command line
def test_the_command_line_takes_several_adapters(three, job, capsys):  # noqa: F811
    argv = [str(job), "--model", "qwen3", "--adapter", A, "--adapter", B, "--set-id", "fresh-1", "--attempts", "1",
            "--poll", "0.001", "--url", three.url, "--out", str(job / "out.json")]
    assert taskscores.main(argv) == 0 and batches(three) == [[], [(A, 1.0)], [(B, 1.0)]]
    out = capsys.readouterr().out
    assert f"{A} (strength 1):" in out and f"{B} (strength 1):" in out and out.count("Verdict:") == 2
    assert "because 2 variants were compared" in out and "at least 7 tasks" in out
    three.calls.clear()
    assert taskscores.main([*argv, "--scale", "0.5", "--scale=-1e-05"]) == 0
    assert batches(three) == [[], [(A, 0.5)], [(B, -1e-05)]]
    assert taskscores.main([*argv, "--scale", "1", "--scale", "1", "--scale", "1"]) == 1
    assert "once per --adapter" in capsys.readouterr().err
    # a variant that did not finish: exit code 5, and the finished one is still judged
    three.stop_reason_for[f"run{len(three.order) + 3}"] = "No credits left."
    assert taskscores.main(argv) == 5
    out = capsys.readouterr()
    assert "1 of 2 variants did not finish" in out.err and out.out.count("Verdict:") == 1
    assert "Not compared." in out.out and "because 2 variants" not in out.out  # one comparable variant: m = 1


def test_the_page_passes_adapters_and_strengths_to_the_command_line(tmp_path):
    one = taskscores_command(tmp_path, "a.gguf", "m", scale=[1.0])
    assert one == taskscores_command(tmp_path, "a.gguf", "m") and not any(x.startswith("--scale") for x in one)
    cmd = taskscores_command(tmp_path, ["a.gguf", "b.gguf"], "m", scale=[1.0, -1e-05])
    args = taskscores.build_parser().parse_args(cmd[3:])
    assert args.adapter == ["a.gguf", "b.gguf"] and args.scale == [1.0, -1e-05]


# ------------------------------------------------------------------------------------------------ the page
ARM = {"id": "r", "status": "done", "summary": {"solved": 3, "scored": 9, "rate": 1 / 3,
                                                "perFamily": {"xor": {"solved": 3, "scored": 9, "rate": 1 / 3}}}}


def variant(name, differences=(), status="done", **over):
    rows = pairs_of(list(differences))
    done = status == "done"
    return {"adapter_name": name, "scale": 1.0, "label": f"{name} (strength 1)", "status": status, "error": None,
            "adapter": {**ARM, "id": name}, "comparable": True if done else None, "refusal_reason": None,
            "pairs": {"paired": len(rows), "counts": {"both": len(rows)}, "tasks": rows} if done else None, **over}


def write_variants(run, variants, **over):
    folder = run / "taskscores"
    folder.mkdir(exist_ok=True)
    doc = {"id": "scores-1", "status": "done", "phase": "done", "comparable": True, "updated": 1.0, "base": ARM,
           "adapter": variants[0]["adapter"], "variants": variants, **over}
    (folder / "scores-1.json").write_text(json.dumps(doc), encoding="utf-8")
    return folder / "scores-1.json"


def texts(user, marker):
    """The texts of the labels with a marker, in the order of the page."""
    return [e.text for e in sorted(user.find(marker=marker).elements, key=lambda e: e.id)]


def test_a_variant_is_judged_only_in_a_final_file():
    doc = {"status": "running", "variants": [variant(A, [1] * 6), variant(B, status="running")]}
    comp = taskscores_page.summarize_comparison(doc)
    assert [v["judged"] for v in comp["variants"]] == [False, False]
    comp = taskscores_page.summarize_comparison({**doc, "status": "stopped"})
    assert [v["judged"] for v in comp["variants"]] == [True, False] and comp["compared"] == 1
    old = taskscores_page.summarize_comparison({"status": "done", "comparable": True, "base": ARM, "adapter": ARM})
    assert old["variants"] == [] and old["comparable"]


@pytest.mark.anyio
@pytest.mark.usefixtures("keep_modules")
async def test_the_page_shows_one_table_and_judges_with_the_stricter_bar(env):  # noqa: F811
    run = make_run(env)
    write_variants(run, [
        variant(A, [1] * 7 + [0]),  # p = 0.031: better on its own, not against 0.05 / 2
        variant(B, [1] * 8),
        variant(C, status="failed", error="The run did not finish (No credits left.).", adapter=None),
        variant("other", [1] * 8, comparable=False, refusal_reason="different context lengths (1 vs 2)", pairs=None),
    ], status="stopped", comparable=None, error="1 of 4 variants did not finish: x.")
    env["mp"].setattr(taskscores_page, "get_suite_client", Suite)
    env["mp"].setattr(taskstats, "training_tasks", lambda _run: taskstats.TrainingTasks("cache", frozenset(["t000"])))
    async with simulate() as user:
        await user.open("/compare")
        user.find(kind=ui.tab, content="Task scores").click()
        await user.should_see("4 variants", retries=50)
        await user.should_see("because 2 variants were compared", retries=50)
        assert texts(user, "ts-row-verdict") == ["too close to tell", "better", "failed", "not comparable"]
        assert texts(user, "ts-reason") == ["The run did not finish (No credits left.).",
                                            "different context lengths (1 vs 2)"]
        await user.should_see("1 of 8 tasks were in this run's training data.")
        await user.should_see("0.016")  # p of the second: 2 / 2**7, on the tasks never in the data
        assert len(user.find(marker="ts-details").elements) == 3  # none for a variant without a run


@pytest.mark.anyio
@pytest.mark.usefixtures("keep_modules")
async def test_the_page_gives_no_verdict_while_the_job_runs(env):  # noqa: F811
    run = make_run(env)
    write_variants(run, [variant(A, [1] * 8), variant(B, status="running"), variant(C, status="waiting", adapter=None)],
                   status="running", phase="adapter", comparable=None)
    env["mp"].setattr(taskscores_page, "get_suite_client", Suite)
    env["mp"].setattr(taskstats, "training_tasks", lambda _run: pytest.fail("nothing to judge yet"))
    async with simulate() as user:
        await user.open("/compare")
        user.find(kind=ui.tab, content="Task scores").click()
        await user.should_see(f"Running variant 2 of 3 ({B} (strength 1))", retries=50)
        assert texts(user, "ts-row-verdict") == ["finished", "running", "waiting"]
        await user.should_not_see("Verdict:")


@pytest.mark.anyio
@pytest.mark.usefixtures("keep_modules")
async def test_the_page_starts_several_variants_and_refuses_a_duplicate(env):  # noqa: F811
    run = make_run(env)
    for name in ("a", "b"):
        (run / "exports" / f"step-5-{name}").mkdir(parents=True)
        (run / "exports" / f"step-5-{name}" / f"{name}.gguf").write_bytes(b"1")
    env["mp"].setattr(taskscores_page, "get_suite_client", Suite)
    st = env["state"]
    started: list[dict] = []
    env["mp"].setattr(st.taskscores, "start", lambda work, config, **kw: started.append(kw))
    async with simulate() as user:
        await user.open("/compare")
        user.find(kind=ui.tab, content="Task scores").click()
        await user.should_see("LLM Suite connected", retries=50)
        rows = lambda marker: sorted(user.find(marker=marker).elements, key=lambda e: e.id)  # noqa: E731
        assert len(rows("ts-adapter")) == 1
        user.find(marker="ts-add").click()
        first, second = rows("ts-adapter")
        assert first.value != second.value  # a new row takes a file no row has yet
        second.set_value(first.value)
        user.find(marker="ts-start").click()
        await user.should_see("listed twice")
        rows("ts-scale")[1].set_value(0)
        user.find(marker="ts-start").click()
        await user.should_see("Every strength must be a number other than 0")
        assert started == []
        rows("ts-scale")[1].set_value(0.5)
        user.find(marker="ts-start").click()
        assert await wait_for(lambda: started)
        assert started[0]["adapter"] == [first.value] * 2 and started[0]["scale"] == [1.0, 0.5]
        for _ in range(6):
            user.find(marker="ts-add").click()
        assert len(rows("ts-adapter")) == 6 and not rows("ts-add")[0].enabled


@pytest.mark.anyio
@pytest.mark.usefixtures("keep_modules")
@pytest.mark.parametrize("current", [None, "run9"])
async def test_stop_between_two_runs_is_noted_for_the_job(env, current):  # noqa: F811
    """No run is under way in the file (or it has just ended in LLM Suite): the marker alone holds the next one back."""
    run = make_run(env)
    st = env["state"]
    work = run / "taskscores" / "run-1"
    st.taskscores = jobs.TaskScoresJob(folder=env["app"], cwd=env["tmp"], command=lambda cfg, work, **kw: [
        sys.executable, "-c", "import time; time.sleep(60)"])
    st.taskscores.start(work, None, run_dir=str(run), adapter=["a", "b"], model="m")
    score = work.parent / "scores-1.json"
    score.write_text(json.dumps({"id": "scores-1", "status": "running", "phase": "adapter", "active_batch_id":
                                 "run1" if current is None else None, "updated": 1.0}), encoding="utf-8")
    there = Suite()
    env["mp"].setattr(taskscores_page, "get_suite_client", lambda: there)
    try:
        async with simulate() as user:
            await user.open("/compare")
            user.find(kind=ui.tab, content="Task scores").click()
            await user.should_see("LLM Suite connected", retries=50)
            user.find(marker="ts-stop").click()
            await user.should_see("no further run will be started", retries=50)
            await asyncio.sleep(0.2)
            assert score.with_suffix(".stop").exists() and there.stopped == []
            assert read_json(score)["status"] == "running"
    finally:
        jobs._kill_tree(st.taskscores._proc)  # noqa: SLF001
