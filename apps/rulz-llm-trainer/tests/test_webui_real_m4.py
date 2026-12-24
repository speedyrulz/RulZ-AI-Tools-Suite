"""The M4 evaluation pages against what the REAL code writes (CPU, tiny random Qwen3, no GPU, no network): a run with probes
and preference pairs, a Train + helper run with the real helper subprocess (both "cards" the CPU), a pairs-only run, and
the comparison files `python -m rulzllm.taskscores` writes against a fake LLM Suite HTTP server (the one test_suite_client
uses). The pages' helpers and NiceGUI's user simulation read those files, so a reader that does not match a writer (a
field name, a null, a state) shows up here and not on a rented box. The M3 lesson: pages that had only seen fake JSON had
a real mismatch."""
import asyncio
import json
import logging
import shutil
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

pytest.importorskip("nicegui.testing.user_simulation")
from conftest import make_re_sample, write_jsonl  # noqa: E402
from nicegui import core, ui  # noqa: E402
from nicegui.testing.user_simulation import user_simulation  # noqa: E402
from test_suite_client import FakeSuite, closed_port  # noqa: E402
from test_train_support import make_cfg  # noqa: E402

from rulzllm import evals, taskscores, train  # noqa: E402
from rulzllm.suite import SuiteClient  # noqa: E402
from rulzllm.webui import compare_page, jobs, monitor_page, runconfig, state, taskscores_page, votes  # noqa: E402

MAIN = Path(__file__).with_name("webui_sim_main.py")
PROBES = [{"id": "alpha", "prompt": "Find the license key for alice.", "max_new_tokens": 5},
          {"id": "beta", "messages": [{"role": "user", "content": "What does the function at 0x401000 do?"}],
           "max_new_tokens": 4},
          {"id": "huge", "prompt": "Answer at great length.", "max_new_tokens": 2000}]  # never run: over data.max_tokens
CARDS = [{"index": 0, "name": "Card 0", "gb": 16.0, "free_gb": 15.1}, {"index": 1, "name": "Card 1", "gb": 16.0, "free_gb": 14.9}]
ADAPTER = "run-step3-lora-f32"


def pair_row(i):
    return {"prompt": [{"role": "user", "content": f"Request {i}: find the key."}], "chosen": "The key is 5A13.",
            "rejected": f"Nope {i}.", "meta": {"id": f"req-{i}", "source": "alts"}}


def status_of(job):
    return json.loads((Path(job) / "status.json").read_text(encoding="utf-8"))


def read_json(path):
    for attempt in range(40):
        try:
            return json.loads(Path(path).read_text(encoding="utf-8"))
        except PermissionError:  # on Windows a file is briefly locked while the CLI replaces it (as jobs.read_json)
            if attempt == 39:
                raise
            time.sleep(0.05)


def drop_copy(job):
    """The run has no prompts copy (an earlier trainer's run): the page falls back to the probes file config.yaml names."""
    manifest_path = Path(job) / "probes" / "manifest.json"
    manifest = read_json(manifest_path)
    name = manifest.pop("prompts", None)
    if name:
        (Path(job) / "probes" / name).unlink(missing_ok=True)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def repoint(job, probes_file):
    """The run's config.yaml names another probes file."""
    import yaml

    path = Path(job) / "config.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["eval"]["probes"] = str(probes_file)
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")


def cli(job, fake, out, *extra):
    """The real `python -m rulzllm.taskscores` (in this process) against the fake LLM Suite; returns its exit code."""
    return taskscores.main([str(job), "--model", "qwen3-8b-q8_0", "--adapter", ADAPTER, "--url", fake.url, "--api-key", "",
                            "--poll", "0.01", "--attempts", "1", "--out", str(out), *extra])


@pytest.fixture(scope="module")
def real(tmp_path_factory, tiny_model_dir):
    """Every file the pages read, written by the real code."""
    root = tmp_path_factory.mktemp("real_m4")
    data = write_jsonl(root / "train.jsonl", [make_re_sample(f"s1-keygen-{i:03d}", turns=2 + i % 3) for i in range(12)])
    probes = root / "probes.jsonl"
    probes.write_text("".join(json.dumps(r) + "\n" for r in PROBES), encoding="utf-8")
    (root / "ev").mkdir()
    pairs = write_jsonl(root / "ev" / "pairs.jsonl", [pair_row(i) for i in range(4)])
    ev = {"probes": str(probes), "pairs": [str(pairs)], "pairs_every": 2, "max_new_tokens": 5}
    save = {"save_every": 5, "keep_checkpoints": 3}
    out: dict = {"root": root, "probes": probes, "pairs": pairs}
    out["run_one"] = root / "run-one"
    train.run(make_cfg(out["run_one"], tiny_model_dir, data, train=save, eval=ev))
    out["run_helped"] = root / "run-helped"
    train.run(make_cfg(out["run_helped"], tiny_model_dir, data, train=save, eval=ev,
                       gpus={"mode": "train_helper", "devices": [0, 1]}), devices=["cpu", "cpu"])
    out["run_pairs"] = root / "run-pairs"
    train.run(make_cfg(out["run_pairs"], tiny_model_dir, data, train={"max_steps": 3, "save_every": 3},
                       eval={"pairs": [str(pairs)]}))
    # the comparison files, from the real CLI against the fake LLM Suite
    fake = FakeSuite()
    folder = root / "scores"
    out["fake"], out["scores"] = fake, {}
    job = root / "scores-job"
    job.mkdir()
    assert cli(job, fake, folder / "ok.json", "--set-id", "fresh-1") == 0
    fake.adapter_context = 8192  # the second arm ran with another context: refused, shown apart
    assert cli(job, fake, folder / "refused.json", "--set-id", "fresh-1") == 0
    fake.adapter_context = None
    assert taskscores.main([str(job), "--model", "no-such-model", "--adapter", ADAPTER, "--url", fake.url, "--api-key", "",
                            "--out", str(folder / "error.json")]) == 3
    fake.polls = 3
    snap = {}

    def snapshot(bid, polls):  # a copy of the file while the adapter arm is running (the CLI waits for this answer)
        live = folder / "live-src.json"
        if polls == 2 and "text" not in snap and live.is_file() and read_json(live).get("phase") == "adapter":
            snap["text"] = live.read_text(encoding="utf-8")

    fake.on_get_batch = snapshot
    assert cli(job, fake, folder / "live-src.json", "--set-id", "fresh-1") == 0
    fake.on_get_batch, fake.polls = None, 2
    (folder / "live-src.json").unlink()
    assert "text" in snap
    (folder / "live.json").write_text(snap["text"], encoding="utf-8")
    for name in ("ok", "refused", "error", "live"):
        out["scores"][name] = folder / f"{name}.json"
    gguf = out["run_one"] / "export"
    gguf.mkdir(exist_ok=True)
    # a stand-in for the Export page's file: its name and its size are those of the fake LLM Suite's adapter (5 bytes)
    (gguf / f"{ADAPTER}.gguf").write_bytes(b"GGUF\0")
    yield out
    fake.close()


# --------------------------------------------------------------------------------------------------------------------
# What the real run wrote
# --------------------------------------------------------------------------------------------------------------------

def test_the_real_files_have_the_shapes_the_pages_read(real):
    st = status_of(real["run_one"])
    assert st["probes"]["done_steps"][0] == 0 and st["probes"]["refused"] == 1 and st["probes"]["count"] == 3
    assert all(len(r) == 4 for r in st["preference"]) and st["preference_info"]["scored"] == 4
    assert st["probe_info"]["long"] == 1 and st["eval_seconds"] > 0 and st["eval_errors"] == [] and "helper" not in st
    rows = [json.loads(x) for x in (real["run_one"] / "probes" / "step-0.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in rows] == ["alpha", "beta", "huge"] and "prompt" not in rows[0]  # no prompt in the rows
    assert rows[2]["finish"] == "refused" and "data.max_tokens" in rows[2]["reason"] and rows[2]["text"] == ""
    hs = status_of(real["run_helped"])
    assert hs["helper"]["state"] == "stopped" and hs["helper"]["process"]["running"] is False
    ps = status_of(real["run_pairs"])
    assert ps.get("probes") is None and ps["preference"][0][0] == 0 and "helper" not in ps


def test_monitor_helpers_read_the_real_status(real):
    st = status_of(real["run_one"])
    pts, base, latest = monitor_page.preference_data(st)
    assert [p[0] for p in pts] == [r[0] for r in st["preference"]] and base == st["preference"][0][1] * 100
    assert latest["step"] == st["preference"][-1][0] and latest["n"] == 4
    summary = monitor_page.probe_progress_summary(st, monitor_page.read_helper(real["run_one"], st), real["run_one"])
    assert summary["done_steps"] == st["probes"]["done_steps"] and summary["count"] == 3 and summary["not_run"] == 1
    assert summary["helper_line"] is None and summary["notes"] == ["1 probe is too long for the longest sample "
                                                                   "(data.max_tokens) and is never run."]
    extra = monitor_page.preference_extra(st)
    pt = st["preference_per_token"][-1]
    assert extra[0].startswith(f"Preference accuracy, per token {pt[1] * 100:.1f}% (step {pt[0]})") and "4 pairs scored of 4 read: 4 not in its training data" in extra[1]
    assert "evaluation only" in extra[1] and len(extra) == 2
    hs = status_of(real["run_helped"])
    helper = monitor_page.read_helper(real["run_helped"], hs)
    assert helper["process"]["exit_code"] == 0 and helper["state"] == "stopped"  # status.json's block under helper.json's
    view = monitor_page.helper_view(helper)
    assert view["line"] == "Helper (cpu): Stopped" and view["tone"] == "info" and view["result"] is None
    assert view["skipped"] is None or view["skipped"].startswith("Skipped checkpoints: step ")
    assert any("helper scores the pairs at checkpoints only" in line for line in monitor_page.preference_extra(hs))
    assert monitor_page.probe_progress_summary(status_of(real["run_pairs"]), None, real["run_pairs"]) is None


def test_a_helper_that_is_gone_or_crashed_is_not_shown_as_busy(real):
    helper = {**status_of(real["run_helped"])["helper"], "state": "evaluating", "done": [],
              "process": {"pid": 1, "running": True, "exit_code": None},
              "current": {"step": 5, "what": "probes", "since": time.time()}}
    busy = monitor_page.helper_view(helper)
    assert busy["line"] == "Helper (cpu): Evaluating (step 5, probes)" and busy["tone"] == "ok"
    gone = monitor_page.helper_view({**helper, "process": {"pid": 1, "running": False, "exit_code": 7}})
    assert "Ended without saying so" in gone["line"] and gone["tone"] == "danger"
    crashed = monitor_page.helper_view({**helper, "state": "crashed", "error": "boom", "result": "crashed",
                                        "process": {"pid": 1, "running": False, "exit_code": 7}})
    assert crashed["line"].endswith("Crashed") and crashed["error"] == "boom" and "helper.log" in crashed["result"]


def test_a_refused_start_names_the_files_the_trainer_would_refuse(real, tmp_path):
    form = runconfig.form_defaults(str(tmp_path))
    assert runconfig.eval_file_problem(form) is None
    form.update(eval_probes=str(real["probes"]), eval_pairs=[str(real["pairs"])])
    assert runconfig.eval_file_problem(form) is None
    form["eval_probes"] = str(tmp_path / "nope.jsonl")
    problem = runconfig.eval_file_problem(form)
    assert problem.field == "eval_probes" and "nope.jsonl is not a file" in problem.message
    form.update(eval_probes="", eval_pairs=[str(real["pairs"]), str(tmp_path / "gone.jsonl")])
    assert runconfig.eval_file_problem(form).field == "eval_pairs"
    form.update(eval_probes="probes.jsonl", eval_pairs=[])  # a relative path means the trainer's folder
    assert runconfig.eval_file_problem(form) is not None
    assert runconfig.eval_file_problem(form, cwd=real["root"]) is None
    # and the trainer's own message, when the run was started anyway, reaches the Monitor
    cfg = make_cfg(tmp_path / "j", real["root"], real["root"] / "train.jsonl", eval={"probes": str(tmp_path / "nope.jsonl")})
    with pytest.raises(evals.ProbeFileError) as e:
        evals.check_files(cfg)
    lines = monitor_page.error_messages(None, {"exit_code": 1, "mode": "start"}, f"12:00 ERROR {e.value}")
    assert "ended with exit code 1" in lines[0] and "nope.jsonl is not a file" in lines[0]


# --------------------------------------------------------------------------------------------------------------------
# Compare: the prompts, the answers
# --------------------------------------------------------------------------------------------------------------------

def test_compare_reads_the_real_probe_files_and_prompts(real):
    job = real["run_one"]
    assert compare_page.probe_steps(job) == status_of(job)["probes"]["done_steps"]
    a, b = compare_page.read_probes(job, 0), compare_page.read_probes(job, status_of(job)["probes"]["last_step"])
    assert list(a) == ["alpha", "beta", "huge"] and compare_page.common_probe_ids(a, b) == ["alpha", "beta", "huge"]
    prompts = compare_page.read_probe_prompts(job)
    assert list(prompts) == ["alpha", "beta", "huge"]  # (the engine's copy writes messages: "[user] ..."; the file, prompt)
    assert prompts["alpha"].endswith("Find the license key for alice.") and prompts["huge"].endswith("Answer at great length.")
    assert prompts["beta"].endswith("What does the function at 0x401000 do?")
    assert compare_page.prompts_note(job, prompts) is None
    assert compare_page.answer_text(a["huge"]) == a["huge"]["reason"] and "tokens exceed" in a["huge"]["reason"]
    assert compare_page._meta_line(a["huge"]) == "not run" and compare_page._meta_line(a["alpha"]).endswith("cut at the answer limit")


def test_compare_warns_when_the_probes_file_changed_or_is_gone(real, tmp_path):
    job = tmp_path / "run"
    shutil.copytree(real["run_one"], job, ignore=shutil.ignore_patterns("checkpoints", "data_cache", "export"))
    drop_copy(job)
    mine = tmp_path / "my-probes.jsonl"
    shutil.copy(real["probes"], mine)
    repoint(job, mine)
    prompts = compare_page.read_probe_prompts(job)
    assert prompts["alpha"] and compare_page.prompts_note(job, prompts) is None  # the same bytes: the manifest's hash
    mine.write_text(mine.read_text(encoding="utf-8") + json.dumps({"id": "extra", "prompt": "More."}) + "\n", encoding="utf-8")
    assert "changed after these answers" in compare_page.prompts_note(job, compare_page.read_probe_prompts(job))
    mine.unlink()
    assert compare_page.read_probe_prompts(job) == {}
    assert "could not be read" in compare_page.prompts_note(job, {})


# --------------------------------------------------------------------------------------------------------------------
# Task scores: the real comparison files
# --------------------------------------------------------------------------------------------------------------------

def test_taskscores_summaries_of_the_real_files(real):
    ok = taskscores_page.summarize_comparison(read_json(real["scores"]["ok"]))
    assert ok["final"] and ok["comparable"] and ok["refusal_reason"] is None and not ok["in_progress"]
    assert (ok["base"]["solved"], ok["base"]["scored"], ok["base"]["rate"]) == (1, 2, 50.0)
    assert (ok["adapter"]["solved"], ok["adapter"]["scored"], ok["adapter"]["rate"]) == (2, 2, 100.0)
    assert ok["base"]["per_family"] == {"pe": {"solved": 0, "scored": 1, "rate": 0.0}, "xor": {"solved": 1, "scored": 1, "rate": 100.0}}
    assert ok["adapter"]["adapters"] == [{"name": ADAPTER, "scale": 1.0}] and ok["base"]["adapters"] == []
    assert ok["adapter_name"] == ADAPTER and ok["set_label"] == "Fresh" and ok["base"]["finished"] == 2
    assert ok["pairs_line"] == "Try by try (2 paired): 1 solved by both, 1 only with the adapter, 0 only without it, 0 by neither."
    refused = taskscores_page.summarize_comparison(read_json(real["scores"]["refused"]))
    assert refused["final"] and not refused["comparable"] and "different context lengths" in refused["refusal_reason"]
    assert refused["pairs_line"] is None and refused["adapter"]["solved"] == 2
    error = taskscores_page.summarize_comparison(read_json(real["scores"]["error"]))
    assert error["status"] in ("error", "failed") and not error["final"] and not error["in_progress"] and not error["comparable"]
    assert "no model called" in error["error"] and not error["base"]["present"] and error["base"]["rate"] is None
    live = taskscores_page.summarize_comparison(read_json(real["scores"]["live"]))
    assert live["in_progress"] and not live["final"] and live["phase"] == "adapter" and live["active_batch_id"]
    assert live["base"]["status"] == "done" and live["adapter"]["status"] == "running" and live["adapter"]["present"]


def test_the_active_batch_is_the_running_files_not_an_old_ones(real, tmp_path):
    job = tmp_path / "job"
    (job / "taskscores").mkdir(parents=True)
    assert taskscores_page.active_batch_id(job) is None
    shutil.copy(real["scores"]["live"], job / "taskscores" / "live.json")
    assert taskscores_page.active_batch_id(job) == read_json(real["scores"]["live"])["active_batch_id"]
    newer = {**read_json(real["scores"]["ok"]), "updated": time.time() + 60}  # a newer, finished file: nothing is running
    (job / "taskscores" / "ok.json").write_text(json.dumps(newer), encoding="utf-8")
    assert taskscores_page.active_batch_id(job) is None


def test_probe_suite_through_the_real_client(real, tmp_path, monkeypatch):
    fake = real["fake"]
    info = taskscores_page.probe_suite(SuiteClient(fake.url, "", sleep=lambda s: None))
    assert info["ok"] and [m["name"] for m in info["models"]] == ["qwen3-8b-q8_0", "llama-3-8b"]
    assert info["sets"][0]["id"] == "fresh-1" and info["busy"] is None
    fake.active = "run99"
    try:
        assert taskscores_page.probe_suite(SuiteClient(fake.url, "", sleep=lambda s: None))["busy"] == "run99"
    finally:
        fake.active = None
    down = taskscores_page.probe_suite(SuiteClient(f"http://127.0.0.1:{closed_port()}", "", sleep=lambda s: None))
    assert not down["ok"] and "not running or its API server is off" in down["error"] and down["busy"] is None
    wrong_key = fake.api_key
    fake.api_key = "secret"
    try:
        refused = taskscores_page.probe_suite(SuiteClient(fake.url, "nope", sleep=lambda s: None))
        assert not refused["ok"] and "refused the API key" in refused["error"]
    finally:
        fake.api_key = wrong_key


# --------------------------------------------------------------------------------------------------------------------
# The pages, in NiceGUI's user simulation, fed the real files
# --------------------------------------------------------------------------------------------------------------------

@pytest.fixture
def anyio_backend():
    return "asyncio"


@asynccontextmanager
async def simulate():
    async with user_simulation(main_file=MAIN) as user:
        if not hasattr(core.app.config, "reconnect_timeout"):
            core.app.config.reconnect_timeout = 3.0
        yield user


async def wait_until(fn, seconds=60.0):
    end = time.time() + seconds
    while time.time() < end:
        if fn():
            return True
        await asyncio.sleep(0.1)
    return False


@pytest.fixture
def env(tmp_path, monkeypatch, caplog, real):
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    monkeypatch.setenv("RULZLLM_APP_DIR", str(app_dir))
    monkeypatch.setenv("APPDATA", str(tmp_path / "Roaming"))
    st = state.reset()
    st.gpu, st.gpu_loaded = None, True
    st.gpus, st.gpus_loaded = list(CARDS), True
    st.form.update(name="x", model_path="Qwen/Qwen3-8B", sources=[{"path": "C:/d/train.jsonl", "kind": "re"}])
    caplog.set_level(logging.ERROR)

    def adopt(name, *scores):
        """A copy of one real run in the output folder (with the named comparison files), shown by the Monitor."""
        dest = st.output_root() / name
        src = real["run_" + name.removeprefix("run-")]
        shutil.copytree(src, dest, ignore=shutil.ignore_patterns("data_cache"))
        for s in scores:
            (dest / "taskscores").mkdir(exist_ok=True)
            shutil.copy(real["scores"][s], dest / "taskscores" / f"scores-{s}.json")
        st.monitor_job = str(dest)
        return dest

    def point_at(url):
        """LLM Suite's settings.json (where the client and the CLI subprocess find the API server)."""
        folder = tmp_path / "Roaming" / "RulZ LLM Suite"
        folder.mkdir(parents=True, exist_ok=True)
        port = int(url.rsplit(":", 1)[1])
        (folder / "settings.json").write_text(json.dumps({"apiServer": {"port": port, "apiKey": ""}}), encoding="utf-8")

    yield {"state": st, "app": app_dir, "tmp": tmp_path, "adopt": adopt, "point_at": point_at, "mp": monkeypatch}
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert not errors, errors


def text_of(user, marker):
    return user.find(marker=marker).elements.pop().text


@pytest.mark.anyio
async def test_monitor_shows_the_real_probe_and_preference_files(env, real):
    run = env["adopt"]("run-one")
    st = status_of(run)
    last = st["preference"][-1]
    async with simulate() as user:
        await user.open("/monitor")
        await user.should_see(f"Step {st['step']} of {st['steps']}")
        expected = (f"Preference accuracy: {last[1] * 100:.1f}% (step {last[0]}), base {st['preference'][0][1] * 100:.1f}%, "
                    f"margin {last[2]:.3f}, {last[3]} pairs")
        assert text_of(user, "pref-summary") == expected
        pt = st["preference_per_token"][-1]
        await user.should_see(f"Preference accuracy, per token {pt[1] * 100:.1f}% (step {pt[0]})")
        await user.should_see("4 pairs scored of 4 read: 4 not in its training data (every pair: evaluation only)")
        steps = ", ".join("base (step 0)" if s == 0 else f"step {s}" for s in st["probes"]["done_steps"])
        await user.should_see(f"Probes done: {steps}")
        await user.should_see(f"3 probes; 1 not run (too long or out of memory); Probes time: {st['probes']['seconds']:.1f} s")
        await user.should_see("1 probe is too long for the longest sample (data.max_tokens) and is never run.")
        await user.should_see("The run paused for evaluation:")
        await user.should_see("Open Compare")
        with pytest.raises(AssertionError):
            await user.should_see("Helper (")


@pytest.mark.anyio
async def test_monitor_shows_the_real_helper_run(env, real):
    run = env["adopt"]("run-helped")
    st = status_of(run)
    async with simulate() as user:
        await user.open("/monitor")
        await user.should_see("Helper (cpu): Stopped")
        steps = ", ".join("base (step 0)" if s == 0 else f"step {s}" for s in st["probes"]["done_steps"])
        await user.should_see(f"Probes done: {steps}")
        await user.should_see("The helper scores the pairs at checkpoints only.")
        assert st["probe_info"]["long"] == 1 and st["probe_info"]["read"] == 3  # (helper mode writes it too now)
        await user.should_see("1 probe is too long for the longest sample (data.max_tokens) and is never run.")
        if st["helper"]["skipped"]:
            await user.should_see("Skipped checkpoints: step")
        for msg in st["eval_errors"]:
            await user.should_see(msg)


@pytest.mark.anyio
async def test_monitor_shows_a_run_with_only_pairs(env, real):
    run = env["adopt"]("run-pairs")
    st = status_of(run)
    async with simulate() as user:
        await user.open("/monitor")
        await user.should_see(f"Step {st['step']} of {st['steps']}")
        await user.should_see("Preference accuracy:")
        with pytest.raises(AssertionError):
            await user.should_see("Probes done:")
        with pytest.raises(AssertionError):
            await user.should_see("Open Compare")


@pytest.mark.anyio
async def test_compare_shows_the_real_answers_side_by_side_and_tallies_a_blind_vote(env, real):
    run = env["adopt"]("run-one")
    st = status_of(run)
    last = st["probes"]["last_step"]
    base_rows, last_rows = compare_page.read_probes(run, 0), compare_page.read_probes(run, last)
    env["mp"].setattr(votes.secrets, "randbelow", lambda n: 1)  # swap: X is the checkpoint, Y the base
    env["mp"].setattr(taskscores_page, "get_suite_client", lambda: SuiteClient(real["fake"].url, "", sleep=lambda s: None))
    async with simulate() as user:
        await user.open("/compare")
        await user.should_see("3 probes in common.")
        await user.should_see("Probe: alpha")
        await user.should_see("Find the license key for alice.")
        assert text_of(user, "text-left") == compare_page.answer_text(last_rows["alpha"])
        assert text_of(user, "text-right") == compare_page.answer_text(base_rows["alpha"])
        user.find(marker="vote-left").click()
        await user.should_see(f"X was Step {last}; Y was Base (step 0)")
        await user.should_see(f"Base (step 0) vs Step {last}: 0 – 1 (1 total)")
        saved = votes.load(run)
        assert saved[0]["probe_id"] == "alpha" and saved[0]["winner_step"] == last and saved[0]["blind"] is True
        # the third probe was not run (its prompt and answer budget exceed data.max_tokens): the reason, not a blank
        user.find(marker="next-probe").click()
        await user.should_see("Probe: beta")
        assert "What does the function at 0x401000 do?" in text_of(user, "probe-prompt")
        user.find(marker="next-probe").click()
        await user.should_see("Probe: huge")
        assert "exceed data.max_tokens 1024" in text_of(user, "text-left")
        assert text_of(user, "text-left") == text_of(user, "text-right")
        user.find(marker="vote-tie").click()
        await user.should_see(f"Base (step 0) vs Step {last}: 0 – 1, 1 tie (2 total)")
        user.find(marker="undo-vote").click()
        await user.should_see(f"Base (step 0) vs Step {last}: 0 – 1 (1 total)")
        assert len(votes.load(run)) == 1


@pytest.mark.anyio
async def test_compare_a_helper_run_and_a_changed_probes_file(env, real):
    run = env["adopt"]("run-helped")
    drop_copy(run)
    env["mp"].setattr(taskscores_page, "get_suite_client", lambda: SuiteClient(real["fake"].url, "", sleep=lambda s: None))
    async with simulate() as user:
        await user.open("/compare")
        await user.should_see("3 probes in common.")
        await user.should_see("Find the license key for alice.")
        with pytest.raises(AssertionError):
            await user.should_see("changed after these answers")
    repoint(run, env["tmp"] / "gone.jsonl")
    async with simulate() as user:
        await user.open("/compare")
        await user.should_see("could not be read, so the prompts are not shown")
        await user.should_see("The prompt of this probe is not available.")


@pytest.mark.anyio
async def test_task_scores_page_shows_the_real_comparison_files(env, real):
    env["adopt"]("run-one", "ok", "refused", "error")
    env["point_at"](real["fake"].url)
    ok, refused, error = (read_json(real["scores"][n]) for n in ("ok", "refused", "error"))
    async with simulate() as user:
        await user.open("/compare")
        user.find(kind=ui.tab, content="Task scores").click()
        await user.should_see("LLM Suite connected (2 models, 1 sets)", retries=50)
        await user.should_see(f"Adapter: {ADAPTER}")
        # the finished comparison, side by side
        await user.should_see(ok["base"]["id"])
        await user.should_see(ok["adapter"]["id"])
        await user.should_see("1 / 2")
        await user.should_see("50.0%")
        await user.should_see("100.0%")
        await user.should_see(f"Adapter: {ADAPTER} (strength 1.0)")
        await user.should_see("Try by try (2 paired): 1 solved by both, 1 only with the adapter")
        # the refused one, shown apart with the CLI's own sentence
        await user.should_see(refused["refusal_reason"])
        await user.should_see("Base (separate)")
        # the one that failed before any run began
        await user.should_see(error["error"])
        await user.should_see("Not started yet.")
        assert user.find(marker="ts-start").elements.pop().enabled  # an adapter, a model and LLM Suite: ready


def live_job(st, env, run, live_doc):
    """A task-scores job of this WebUI for `run` that the page believes is running, and the file it is writing."""
    st.taskscores = jobs.TaskScoresJob(folder=env["app"], cwd=env["tmp"],
                                       command=lambda cfg, work, **kw: [sys.executable, "-c", "import time; time.sleep(60)"])
    work = run / "taskscores" / "run-x"
    st.taskscores.start(work, None, run_dir=str(run), adapter="a", model="m")
    score = taskscores_page.score_file_of_job(work)
    score.write_text(json.dumps(live_doc), encoding="utf-8")
    return score


def stop_posts(fake, since):
    return [c for c in fake.calls[since:] if c[1].endswith("/stop")]


@pytest.mark.anyio
async def test_stop_goes_to_this_webuis_job_not_to_the_selected_runs_stale_file(env, real):
    """The compare page's run selector points at run B while the WebUI's job writes run A: Stop still means A's batch."""
    fake = real["fake"]
    run_a = env["adopt"]("run-one")
    run_b = env["adopt"]("run-pairs")
    live = read_json(real["scores"]["live"])
    (run_b / "taskscores").mkdir(exist_ok=True)
    (run_b / "taskscores" / "scores-stale.json").write_text(
        json.dumps({**live, "active_batch_id": "stale99", "updated": time.time() + 600}), encoding="utf-8")
    env["point_at"](fake.url)
    env["mp"].setattr(taskscores_page, "get_suite_client", lambda: SuiteClient(fake.url, "", sleep=lambda s: None))
    st = env["state"]
    live_job(st, env, run_a, live)
    fake.active = live["active_batch_id"]
    try:
        async with simulate() as user:
            await user.open("/compare")  # opens on the Monitor's run (B, adopted last)
            user.find(kind=ui.tab, content="Task scores").click()
            await user.should_see("LLM Suite connected", retries=50)
            await user.should_see("LLM Suite run stale99.", retries=50)  # B's stale file is what the page shows
            before = len(fake.calls)
            user.find(marker="ts-stop").click()
            assert await wait_until(lambda: stop_posts(fake, before), 15)
            assert [c[1] for c in stop_posts(fake, before)] == [f"/v1/re/batches/{live['active_batch_id']}/stop"]
    finally:
        fake.active = None
        jobs._kill_tree(st.taskscores._proc)  # noqa: SLF001


@pytest.mark.anyio
async def test_stop_for_a_stale_file_sends_nothing_and_a_current_one_after_a_restart_stops(env, real):
    fake = real["fake"]
    run = env["adopt"]("run-one")
    live = read_json(real["scores"]["live"])
    (run / "taskscores").mkdir(exist_ok=True)
    (run / "taskscores" / "scores-old.json").write_text(
        json.dumps({**live, "active_batch_id": "stale99", "updated": time.time() + 600}), encoding="utf-8")
    env["point_at"](fake.url)
    env["mp"].setattr(taskscores_page, "get_suite_client", lambda: SuiteClient(fake.url, "", sleep=lambda s: None))
    assert not env["state"].taskscores.is_running()  # no job of this WebUI: the selected run's file is all there is
    async with simulate() as user:
        await user.open("/compare")
        user.find(kind=ui.tab, content="Task scores").click()
        await user.should_see("LLM Suite connected", retries=50)
        assert user.find(marker="ts-stop").elements.pop().visible  # the CLI may have outlived a restart
        for current in (None, live["active_batch_id"]):  # LLM Suite idle, or running somebody else's batch
            fake.active = current
            before = len(fake.calls)
            user.find(marker="ts-stop").click()
            assert await wait_until(lambda: any(c[:2] == ("GET", "/v1/re/batches") for c in fake.calls[before:]), 15)
            await asyncio.sleep(0.5)  # (the answer to that look is what decides: let it finish before the next step)
            await user.should_see("is not running the comparison's batch stale99", retries=30)
            assert stop_posts(fake, before) == []
        # the file's own batch is the one LLM Suite runs: that stops
        fake.active = "stale99"
        fake.batches["stale99"] = {"stopped": None}
        try:
            before = len(fake.calls)
            user.find(marker="ts-stop").click()
            assert await wait_until(lambda: stop_posts(fake, before), 15)
            assert [c[1] for c in stop_posts(fake, before)] == ["/v1/re/batches/stale99/stop"]
        finally:
            fake.active = None
            fake.batches.pop("stale99", None)


@pytest.mark.anyio
async def test_task_scores_page_when_llm_suite_is_not_running_or_busy(env, real):
    fake = real["fake"]
    env["adopt"]("run-one")
    env["point_at"](f"http://127.0.0.1:{closed_port()}")
    async with simulate() as user:
        await user.open("/compare")
        user.find(kind=ui.tab, content="Task scores").click()
        await user.should_see("not running or its API server is off", retries=50)
        assert not user.find(marker="ts-start").elements.pop().enabled
    env["point_at"](fake.url)
    fake.active = "run42"
    try:
        async with simulate() as user:
            await user.open("/compare")
            user.find(kind=ui.tab, content="Task scores").click()
            await user.should_see("run42 is going on in it", retries=50)
            assert not user.find(marker="ts-start").elements.pop().enabled
    finally:
        fake.active = None


@pytest.mark.anyio
async def test_task_scores_start_runs_the_real_cli_and_shows_its_file(env, real):
    fake = real["fake"]
    run = env["adopt"]("run-one")
    env["point_at"](fake.url)  # the CLI subprocess reads the same settings.json the client does
    async with simulate() as user:
        await user.open("/compare")
        user.find(kind=ui.tab, content="Task scores").click()
        await user.should_see("LLM Suite connected (2 models, 1 sets)", retries=50)
        user.find(marker="ts-set").elements.pop().set_value("fresh-1")
        user.find(marker="ts-tries").elements.pop().set_value(1)
        assert user.find(marker="ts-start").elements.pop().enabled
        user.find(marker="ts-start").click()

        def done():
            files = list((run / "taskscores").glob("scores-*.json"))
            return any(read_json(f).get("status") == "done" for f in files)

        assert await wait_until(done, 180), [(q.name, q.read_text(encoding="utf-8", errors="replace")[-3000:]) for q in (run / "taskscores").rglob("*.log")]
        doc = next(read_json(f) for f in (run / "taskscores").glob("scores-*.json"))
        assert doc["comparable"] is True and doc["adapter_name"] == ADAPTER and doc["set_id"] == "fresh-1"
        work = env["state"].taskscores.current_job_dir()
        assert taskscores_page.score_file_of_job(work).name == next((run / "taskscores").glob("scores-*.json")).name
        await user.should_see(f"Comparison: {doc['id']}", retries=100)
        assert doc["options"]["attempts"] == 1, doc["options"]  # the page's Tries field went to the CLI
        await user.should_see(f"Try by try ({doc['pairs']['paired']} paired)", retries=100)


@pytest.mark.anyio
async def test_train_page_refuses_a_missing_probes_file_and_says_when_the_helper_has_nothing_to_do(env, real):
    st = env["state"]
    st.form.update(gpu_mode="train_helper", gpu_second=1, name="m4-real", eval_probes="", eval_pairs=[])
    async with simulate() as user:
        await user.open("/train")
        await user.should_see("Nothing to evaluate yet: set a probes file or preference pairs files")
        st.form["eval_probes"] = str(env["tmp"] / "no-such-probes.jsonl")
        user.find(kind=ui.button, content="Start training").click()
        await user.should_see("no-such-probes.jsonl is not a file", retries=30)
        assert st.jobs.current_job_dir() is None and not (st.output_root() / "m4-real").exists()


# --------------------------------------------------------------------------------------------------------------------
# Fix round: stale files, comparability, inline probes, two-card modes, prompts.jsonl
# --------------------------------------------------------------------------------------------------------------------

def test_a_job_file_and_its_batch(real, tmp_path):
    work = tmp_path / "run-a" / "taskscores" / "run-20261205-120000"
    assert taskscores_page.score_file_of_job(work) == work.parent / "scores-20261205-120000.json"
    assert taskscores_page.batch_in_file(work.parent / "scores-20261205-120000.json") is None
    work.parent.mkdir(parents=True)
    shutil.copy(real["scores"]["live"], work.parent / "scores-20261205-120000.json")
    assert taskscores_page.batch_in_file(work.parent / "scores-20261205-120000.json") == \
        read_json(real["scores"]["live"])["active_batch_id"]
    shutil.copy(real["scores"]["ok"], work.parent / "scores-done.json")
    assert taskscores_page.batch_in_file(work.parent / "scores-done.json") is None


def test_only_a_done_file_with_a_true_comparable_is_a_side_by_side(real):
    ok = read_json(real["scores"]["ok"])
    assert taskscores_page.summarize_comparison(ok)["comparable"] is True
    no_field = {k: v for k, v in ok.items() if k != "comparable"}
    got = taskscores_page.summarize_comparison(no_field)  # a done file without the field
    assert not got["comparable"] and not got["final"] and got["note"] and got["pairs_line"] is None
    starting = {k: v for k, v in read_json(real["scores"]["live"]).items() if k != "comparable"}
    starting["status"] = "starting"
    got = taskscores_page.summarize_comparison(starting)
    assert got["in_progress"] and not got["comparable"] and got["note"]
    assert not taskscores_page.summarize_comparison({**ok, "status": "running"})["comparable"]  # true is no verdict yet


@pytest.mark.anyio
async def test_a_done_file_without_comparable_is_shown_apart_with_a_note(env, real):
    run = env["adopt"]("run-one")
    ok = read_json(real["scores"]["ok"])
    (run / "taskscores").mkdir(exist_ok=True)
    (run / "taskscores" / "scores-foreign.json").write_text(
        json.dumps({k: v for k, v in ok.items() if k != "comparable"}), encoding="utf-8")
    env["point_at"](real["fake"].url)
    env["mp"].setattr(taskscores_page, "get_suite_client", lambda: SuiteClient(real["fake"].url, "", sleep=lambda s: None))
    async with simulate() as user:
        await user.open("/compare")
        user.find(kind=ui.tab, content="Task scores").click()
        await user.should_see("does not say whether the two runs are comparable", retries=50)
        with pytest.raises(AssertionError):
            await user.should_see("Try by try")


def test_inline_probes_never_overwrite_another_runs_file(tmp_path):
    from rulzllm.webui import train_page

    one = [{"id": "p1", "prompt": "Explain a stack frame."}]
    two = [{"id": "p1", "prompt": "Something else entirely."}]
    root = tmp_path / "out"
    first = train_page.probes_save_path(root, "my-run", train_page.probes_body(one))
    train_page.write_probes_file(first, one)
    before = first.read_bytes()
    second = train_page.probes_save_path(root, "my-run", train_page.probes_body(two))  # same run name, other text
    assert second != first
    train_page.write_probes_file(second, two)
    assert first.read_bytes() == before and second.read_bytes() == train_page.probes_body(two)
    # the same text again reuses the file; a file with other content is never replaced
    assert train_page.probes_save_path(root, "my-run", train_page.probes_body(one)) == first
    assert train_page.write_probes_file(first, one) == first and first.read_bytes() == before
    with pytest.raises(FileExistsError):
        train_page.write_probes_file(first, two)
    assert first.read_bytes() == before and sorted(p.name for p in (root / "_probes").iterdir()) == sorted(
        [first.name, second.name])


@pytest.mark.anyio
async def test_saving_different_inline_probes_twice_gives_two_files(env):
    st = env["state"]
    async with simulate() as user:
        await user.open("/train")
        editor = user.find(marker="inline-probes-editor").elements.pop()
        editor.set_value("Explain a stack frame.")
        user.find(marker="save-probes-btn").click()
        await user.should_see("Saved 1 probes", retries=30)
        first = Path(st.form["eval_probes"])
        before = first.read_bytes()
        editor.set_value("What is a heap?")
        user.find(marker="save-probes-btn").click()
        assert await wait_until(lambda: Path(st.form["eval_probes"]) != first, 10)
        second = Path(st.form["eval_probes"])
    assert first.is_file() and second.is_file() and first.read_bytes() == before and second.read_bytes() != before


def test_two_card_modes_are_refused_with_fewer_than_two_cards_once_the_list_is_read():
    from rulzllm.webui import train_page

    for mode in ("two_copies", "split", "train_helper"):
        for n in (0, 1):
            problem = train_page.two_card_problem(mode, n, True)
            assert problem.field == "gpu_mode" and "needs two GPUs" in problem.message
        assert train_page.two_card_problem(mode, 2, True) is None
        assert train_page.two_card_problem(mode, 0, False) is None  # the list is not read (yet): the trainer decides
    assert train_page.two_card_problem("one", 0, True) is None


@pytest.mark.anyio
@pytest.mark.parametrize("mode", ["two_copies", "split", "train_helper"])
async def test_start_refuses_a_saved_two_card_mode_with_one_card(env, mode):
    st = env["state"]
    st.gpus, st.gpus_loaded = CARDS[:1], True
    st.get_gpus = lambda refresh=False: st.gpus  # (the page must not look at this PC's real cards)
    st.form.update(gpu_mode=mode, gpu_primary=0, gpu_second=None, name="needs-two")
    async with simulate() as user:
        await user.open("/train")
        user.find(kind=ui.button, content="Start training").click()
        await user.should_see("needs two GPUs; this PC shows one card", retries=30)
        assert st.jobs.current_job_dir() is None and not (st.output_root() / "needs-two").exists()


def make_prompts_copy(job: Path, rows) -> None:
    (job / "probes").mkdir(parents=True)
    (job / "probes" / "manifest.json").write_text(json.dumps({"probes_sha256": "x", "prompts": "prompts.jsonl"}),
                                                  encoding="utf-8")
    (job / "probes" / "prompts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_compare_reads_the_prompts_copy_first_and_never_the_config_when_it_is_there(tmp_path, monkeypatch):
    job = tmp_path / "run"
    make_prompts_copy(job, [{"id": "alpha", "messages": [{"role": "user", "content": "From the copy."}]},
                            {"id": "beta", "messages": [{"role": "system", "content": "Be brief."},
                                                        {"role": "user", "content": "Second."}]}])

    def boom(*a, **k):
        raise AssertionError("the config file was read although the copy is there")

    monkeypatch.setattr(compare_page, "probes_file_of", boom)
    prompts = compare_page.read_probe_prompts(job)
    assert prompts == {"alpha": "[user] From the copy.", "beta": "[system] Be brief.\n[user] Second."}
    assert compare_page.prompts_note(job, prompts) is None  # no changed-file warning: it is the prompt each answer came from


def test_compare_falls_back_to_the_config_file_when_there_is_no_copy(real, tmp_path):
    job = tmp_path / "run"
    shutil.copytree(real["run_one"], job, ignore=shutil.ignore_patterns("checkpoints", "data_cache", "export"))
    drop_copy(job)
    assert compare_page.prompts_copy_of(job) is None
    assert compare_page.read_probe_prompts(job)["alpha"] == "Find the license key for alice."


def test_the_engines_prompts_copy_is_what_compare_reads(real):
    """probes/prompts.jsonl as the real engine writes it ({id, messages}, file order, too-long probes included) and
    probes/manifest.json naming it."""
    for name in ("run_one", "run_helped"):
        job = real[name]
        manifest = read_json(job / "probes" / "manifest.json")
        assert manifest["prompts"] == "prompts.jsonl" and compare_page.prompts_copy_of(job) == job / "probes" / "prompts.jsonl"
        rows = [json.loads(x) for x in (job / "probes" / "prompts.jsonl").read_text(encoding="utf-8").splitlines()]
        assert [r["id"] for r in rows] == ["alpha", "beta", "huge"] and all(isinstance(r["messages"], list) for r in rows)
        prompts = compare_page.read_probe_prompts(job)
        assert list(prompts) == ["alpha", "beta", "huge"] and prompts["alpha"].endswith("Find the license key for alice.")
        assert compare_page.prompts_note(job, prompts) is None


@pytest.mark.anyio
async def test_compare_shows_the_prompts_from_the_real_copy_even_when_the_probes_file_is_gone(env, real):
    run = env["adopt"]("run-helped")
    repoint(run, env["tmp"] / "gone.jsonl")  # the config file's probes are gone; only the engine's copy can say
    env["mp"].setattr(taskscores_page, "get_suite_client", lambda: SuiteClient(real["fake"].url, "", sleep=lambda s: None))
    async with simulate() as user:
        await user.open("/compare")
        await user.should_see("3 probes in common.")
        assert text_of(user, "probe-prompt").endswith("Find the license key for alice.")
        with pytest.raises(AssertionError):
            await user.should_see("could not be read")
