"""M4: the WebUI for evaluation:
- runconfig round trip of `eval` and `train_helper`
- Train page Evaluation card, inline probes editor, and Train + helper mode
- Monitor page preference accuracy chart, probe progress, helper.json, probe time, and 0.2.0 run without them
- votes.py shuffling, mapping sides back, tally per checkpoint pair, undo, atomic write
- Compare page with M4 probe files and with a 0.2.0 run (none)
- Task scores section with a fake LLM Suite client (not running, refused comparison, finished comparison, Start)
"""
import asyncio
import json
import logging
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
import yaml

from rulzllm import config as rcfg
from rulzllm.webui import (compare_page, jobs, monitor_page, runconfig, state, taskscores_page, train_page, votes)

pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import core, ui  # noqa: E402
from nicegui.testing.user_simulation import user_simulation  # noqa: E402

MAIN = Path(__file__).with_name("webui_sim_main.py")
FAKE = str(Path(__file__).with_name("webui_fake_trainer.py"))
CARDS = [{"index": 0, "name": "RTX 5060 Ti", "gb": 15.9, "free_gb": 15.1},
         {"index": 1, "name": "RTX 4060 Ti", "gb": 15.6, "free_gb": 14.9}]


def filled(**over):
    form = runconfig.form_defaults("C:/out")
    form.update(name="m4-run", model_path="Qwen/Qwen3-8B", sources=[{"path": "C:/d/train.jsonl", "kind": "re"}])
    form.update(over)
    return form


# --------------------------------------------------------------------------------------------------------------------
# runconfig: eval and train_helper
# --------------------------------------------------------------------------------------------------------------------

def test_eval_and_train_helper_round_trip_through_config(tmp_path):
    form = filled(
        gpu_mode="train_helper", gpu_primary=0, gpu_second=1,
        eval_probes="C:/d/probes.jsonl", eval_probe_every=2, eval_max_new_tokens=512,
        eval_pairs=["C:/d/pairs1.jsonl", "C:/d/pairs2.jsonl"], eval_pairs_every=10,
    )
    res = runconfig.build(form, tmp_path / "m4-run")
    assert res.ok, res.problem
    assert res.cfg.gpus.mode == "train_helper" and res.cfg.gpus.devices == [0, 1]
    assert res.cfg.eval.probes == "C:/d/probes.jsonl"
    assert res.cfg.eval.probe_every == 2 and res.cfg.eval.max_new_tokens == 512
    assert res.cfg.eval.pairs == ["C:/d/pairs1.jsonl", "C:/d/pairs2.jsonl"]
    assert res.cfg.eval.pairs_every == 10

    yaml_text = runconfig.to_yaml(res.raw)
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml_text, encoding="utf-8")
    assert rcfg.to_dict(rcfg.load(cfg_path)) == rcfg.to_dict(res.cfg)

    back = runconfig.form_from_dict(yaml.safe_load(yaml_text), "C:/out")
    for key in ("gpu_mode", "gpu_primary", "gpu_second", "eval_probes", "eval_probe_every",
                "eval_max_new_tokens", "eval_pairs", "eval_pairs_every"):
        assert back[key] == form[key], key


def test_0_2_0_config_without_eval_loads_with_defaults():
    raw = {"name": "old", "output_dir": "C:/out/old", "model": {"path": "Qwen/Qwen3-8B"},
           "data": {"sources": [{"path": "C:/a.jsonl"}]}}
    form = runconfig.form_from_dict(raw, "C:/out")
    assert form["eval_probes"] == "" and form["eval_probe_every"] == 1
    assert form["eval_max_new_tokens"] == 256 and form["eval_pairs"] == [] and form["eval_pairs_every"] == 0


@pytest.mark.parametrize("over, field", [
    ({"eval_probe_every": 0}, "eval_probe_every"),
    ({"eval_max_new_tokens": 0}, "eval_max_new_tokens"),
    ({"eval_max_new_tokens": 99999}, "eval_max_new_tokens"),
    ({"eval_pairs_every": -1}, "eval_pairs_every"),
    ({"gpu_mode": "train_helper", "gpu_second": None}, "gpu_second"),
])
def test_eval_and_train_helper_refusals_map_to_their_field(tmp_path, over, field):
    res = runconfig.build(filled(**over), tmp_path / "x")
    assert not res.ok and res.problem.field == field, (over, res.problem)


def test_inline_probes_parser_and_writer(tmp_path):
    rows = train_page.parse_inline_probes(
        'Explain a stack frame.\n\n{"id": "custom", "messages": [{"role": "user", "content": "Hi"}]}\n'
    )
    assert len(rows) == 2
    assert rows[0] == {"id": "p1", "prompt": "Explain a stack frame."}
    assert rows[1]["id"] == "custom" and rows[1]["messages"][0]["content"] == "Hi"
    dest = train_page.write_probes_file(tmp_path / "_probes" / "p.jsonl", rows)
    lines = [json.loads(ln) for ln in dest.read_text(encoding="utf-8").splitlines()]
    assert lines == rows
    with pytest.raises(ValueError, match="not valid JSON"):
        train_page.parse_inline_probes("{bad json")


# --------------------------------------------------------------------------------------------------------------------
# votes.py: shuffle, side mapping, tally, undo, atomic write
# --------------------------------------------------------------------------------------------------------------------

def test_votes_shuffle_maps_sides_back_correctly(tmp_path, monkeypatch):
    # Force swap: randbelow returns 1 -> shown_left=20, shown_right=0
    monkeypatch.setattr(votes.secrets, "randbelow", lambda n: 1)
    left, right = votes.shuffle_sides(0, 20)
    assert (left, right) == (20, 0)
    v1 = votes.record(tmp_path, 0, 20, "p1", left, right, "left", blind=True)
    assert v1["winner"] == "b" and v1["winner_step"] == 20

    # Force unswapped: randbelow returns 0 -> shown_left=0, shown_right=20
    monkeypatch.setattr(votes.secrets, "randbelow", lambda n: 0)
    left2, right2 = votes.shuffle_sides(0, 20)
    assert (left2, right2) == (0, 20)
    v2 = votes.record(tmp_path, 0, 20, "p2", left2, right2, "left", blind=True)
    assert v2["winner"] == "a" and v2["winner_step"] == 0

    v3 = votes.record(tmp_path, 20, 0, "p3", 20, 0, "tie", blind=True)
    assert v3["winner"] == "tie" and v3["winner_step"] is None

    # Tally normalizes (20, 0) and (0, 20) into (0, 20)
    t = votes.tally(tmp_path)
    assert t == {(0, 20): {"a_wins": 1, "b_wins": 1, "ties": 1, "total": 3}}


def test_votes_latest_replaces_earlier_and_undo_removes_last(tmp_path):
    votes.record(tmp_path, 0, 10, "p1", 0, 10, "left", blind=True)   # 0 wins
    votes.record(tmp_path, 0, 10, "p1", 10, 0, "left", blind=True)   # 10 wins (replaces p1)
    assert votes.tally(tmp_path) == {(0, 10): {"a_wins": 0, "b_wins": 1, "ties": 0, "total": 1}}

    removed = votes.undo_last(tmp_path)
    assert removed is not None and removed["winner_step"] == 10
    # Earlier vote on p1 is now the latest again
    assert votes.tally(tmp_path) == {(0, 10): {"a_wins": 1, "b_wins": 0, "ties": 0, "total": 1}}

    votes.undo_last(tmp_path)
    assert votes.tally(tmp_path) == {}
    assert votes.undo_last(tmp_path) is None
    # Atomic write left no .tmp files behind
    assert not list(tmp_path.glob("*.tmp"))


# --------------------------------------------------------------------------------------------------------------------
# Monitor & Task scores pure helpers
# --------------------------------------------------------------------------------------------------------------------

def test_monitor_preference_and_probe_helpers(tmp_path):
    status = {
        "preference": [[0, 0.5, 0.05, 16], [10, 0.75, 0.4, 16]],
        "probes": {"done_steps": [0, 10], "last_step": 10, "count": 2, "seconds": 14.2},
    }
    pts, base_pct, latest = monitor_page.preference_data(status)
    assert pts == [[0, 50.0], [10, 75.0]] and base_pct == 50.0 and latest["accuracy_pct"] == 75.0
    opts = monitor_page.preference_chart_options(pts, base_pct, {"accent": "#ED000D", "border": "#222", "muted": "#888",
                                                                 "faint": "#666", "text": "#eee", "surface": "#111"})
    assert opts["series"][0]["markLine"]["data"][0]["yAxis"] == 50.0
    helper = {"state": "idle", "device": "cuda:1", "done": [10], "skipped": [{"step": 5, "why": "fell behind"}],
              "process": {"pid": 1, "running": True, "exit_code": None}, "result": None}
    summary = monitor_page.probe_progress_summary(status, helper, tmp_path)
    assert summary["done_steps"] == [0, 10] and summary["time_text"] == "14.2 s"
    assert "Skipped checkpoints: step 5 (fell behind)" == summary["skipped_text"]
    assert "Helper (cuda:1): Waiting for the next checkpoint" == summary["helper_line"]
    # a process that has gone while helper.json still says it works is shown as ended
    gone = monitor_page.helper_view({**helper, "state": "evaluating", "process": {"pid": 1, "running": False,
                                                                                   "exit_code": 1}})
    assert "Ended without saying so" in gone["line"] and gone["tone"] == "danger"
    # 0.2.0 run without eval fields
    assert monitor_page.preference_data({"state": "done"}) == ([], None, None)
    assert monitor_page.probe_progress_summary({"state": "done"}, None, tmp_path) is None


def test_taskscores_comparability_is_never_inferred():
    arms = {"base": {"id": "b1", "setId": "s1", "contextLength": 8192, "maxToolRounds": 10,
                     "summary": {"solved": 2, "scored": 6}},
            "adapter": {"id": "a1", "setId": "s1", "contextLength": 8192, "maxToolRounds": 10,
                        "summary": {"solved": 4, "scored": 6}}}
    for status in ("starting", "done"):  # a file without the field: a note, arms apart, no verdict either way
        got = taskscores_page.summarize_comparison({"id": "cmp-1", "status": status, **arms})
        assert got["comparable"] is False and got["final"] is False and got["refusal_reason"] is None
        assert "does not say whether the two runs are comparable" in got["note"]
    done = taskscores_page.summarize_comparison({"id": "c", "status": "done", "comparable": True, **arms})
    assert done["final"] and done["comparable"] and done["note"] is None
    # true on a file that is not done is not a verdict
    assert not taskscores_page.summarize_comparison({"id": "c", "status": "running", "comparable": True, **arms})["comparable"]
    refused = taskscores_page.summarize_comparison({"id": "c", "status": "done", "comparable": False,
                                                    "refusal_reason": "different context lengths (8192 vs 16384)", **arms})
    assert refused["final"] and not refused["comparable"] and "different context lengths" in refused["refusal_reason"]


# --------------------------------------------------------------------------------------------------------------------
# NiceGUI user simulation tests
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


async def wait_until(fn, seconds=15.0):
    end = time.time() + seconds
    while time.time() < end:
        if fn():
            return True
        await asyncio.sleep(0.1)
    return False


def _make_fake_run(out_dir: Path, name: str, shape: str) -> Path:
    run_dir = out_dir / name
    run_dir.mkdir(parents=True, exist_ok=True)
    env = {**__import__("os").environ, "FAKE_SHAPE": shape}
    subprocess.run([sys.executable, FAKE, str(run_dir), "quick"], env=env, check=True, timeout=60)
    return run_dir


@pytest.fixture
def env(tmp_path, monkeypatch, caplog):
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    monkeypatch.setenv("RULZLLM_APP_DIR", str(app_dir))
    monkeypatch.setenv("APPDATA", str(tmp_path / "Roaming"))
    st = state.reset()
    st.gpu, st.gpu_loaded = None, True
    st.gpus, st.gpus_loaded = list(CARDS), True
    st.taskscores = jobs.TaskScoresJob(
        folder=app_dir, cwd=tmp_path,
        command=lambda cfg, work_dir, **kw: [sys.executable, FAKE, str(work_dir), "taskscores"],
    )
    st.form.update(name="m4-test", model_path="Qwen/Qwen3-8B", sources=[{"path": "C:/d/train.jsonl", "kind": "re"}])
    caplog.set_level(logging.ERROR)
    yield {"state": st, "app": app_dir, "out": app_dir / "output", "tmp": tmp_path, "mp": monkeypatch}
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert not errors, errors


@pytest.mark.anyio
async def test_train_page_evaluation_card_inline_probes_and_train_helper(env):
    st = env["state"]
    st.form.update(gpu_mode="train_helper", gpu_second=1)
    async with simulate() as user:
        await user.open("/train")
        await user.should_see("Evaluation")
        await user.should_see("In Train + helper mode, preference pairs run on the helper card at checkpoints only")
        await user.should_see("Primary card is the training card; Second card is the helper card.")
        editor = user.find(marker="inline-probes-editor").elements.pop()
        editor.set_value("Explain a stack frame.\nWhat is a heap?")
        user.find(marker="save-probes-btn").click()
        await user.should_see("Saved 2 probes", retries=30)
        assert Path(st.form["eval_probes"]).is_file()
        # Run folder itself must still be free so Start training won't refuse it
        assert not jobs.job_taken(st.output_root(), st.form["name"])


@pytest.mark.anyio
async def test_monitor_renders_m4_eval_and_hides_for_0_2_0_run(env):
    m4_run = _make_fake_run(env["out"], "run-m4", "train_helper")
    old_run = _make_fake_run(env["out"], "run-020", "one")
    env["state"].monitor_job = str(m4_run)
    async with simulate() as user:
        await user.open("/monitor")
        await user.should_see("Preference accuracy: 81.2% (step 10), base 50.0%")
        await user.should_see("Helper (cuda:1): Waiting for the next checkpoint")
        await user.should_see("Probes done: base (step 0), step 10")
        await user.should_see("Probes time: 14.2 s")
        await user.should_see("Skipped checkpoints: step 5")

        env["state"].monitor_job = str(old_run)
        await user.open("/monitor")
        await user.should_see("Step 10 of 10")
        with pytest.raises(AssertionError):
            await user.should_see("Probes done:")


@pytest.mark.anyio
async def test_compare_page_with_m4_probes_blind_vote_and_undo(env):
    m4_run = _make_fake_run(env["out"], "run-m4", "train_helper")
    env["state"].monitor_job = str(m4_run)
    env["mp"].setattr(votes.secrets, "randbelow", lambda n: 1)  # swap: X=step 10, Y=base
    env["mp"].setattr(taskscores_page, "get_suite_client", lambda: taskscores_page._FallbackClient("offline"))
    async with simulate() as user:
        await user.open("/compare")
        await user.should_see("2 probes in common.")
        await user.should_see("Answer X")
        await user.should_see("Answer Y")
        await user.should_see("Trained step-10 answer for probe 1.")
        await user.should_see("Explain a stack frame.")  # the prompt comes from the probes file config.yaml names
        user.find(marker="vote-left").click()
        await user.should_see("X was Step 10; Y was Base (step 0)")
        await user.should_see("You voted: Step 10 is better.")
        await user.should_see("Base (step 0) vs Step 10: 0 – 1 (1 total)")
        assert len(votes.load(m4_run)) == 1
        user.find(marker="undo-vote").click()
        await user.should_see("No blind votes yet.")
        assert votes.load(m4_run) == []


@pytest.mark.anyio
async def test_compare_page_with_0_2_0_run_shows_plain_empty_state(env):
    old_run = _make_fake_run(env["out"], "run-020", "one")
    env["state"].monitor_job = str(old_run)
    env["mp"].setattr(taskscores_page, "get_suite_client", lambda: taskscores_page._FallbackClient("offline"))
    async with simulate() as user:
        await user.open("/compare")
        await user.should_see("This run has no probe answers yet.")


class _FakeSuiteClient:
    def __init__(self, *, running: bool = True):
        self.running = running
        self.stopped: list[str] = []

    def list_models(self):
        if not self.running:
            raise ConnectionError("connection refused on 127.0.0.1:1234")
        return [{"id": "qwen3-8b", "name": "Qwen3-8B-Q8_0.gguf"}]

    def list_sets(self):
        if not self.running:
            raise ConnectionError("connection refused on 127.0.0.1:1234")
        return [{"id": "set-re-1", "label": "RE fresh seed 42", "count": 6, "seed": 42}]

    def stop_batch(self, batch_id: str, mode: str = "after"):
        self.stopped.append(batch_id)


@pytest.mark.anyio
async def test_taskscores_not_running_refused_and_finished_comparisons(env):
    m4_run = _make_fake_run(env["out"], "run-m4", "train_helper")
    # Add an exported GGUF file so the adapter picker has a choice
    exp = m4_run / "export"
    exp.mkdir(parents=True, exist_ok=True)
    (exp / "run-step10-lora-f32.gguf").write_bytes(b"GGUF" + b"\0" * 32)
    # Also write a refused comparison alongside the finished one from fake trainer
    (m4_run / "taskscores" / "ts-refused.json").write_text(json.dumps({
        "id": "ts-refused-002", "status": "done", "comparable": False,
        "refusal_reason": "Context length mismatch: base used 8192, adapter used 16384.",
        "updated": time.time() + 10,
        "base": {"id": "batch-b-201", "summary": {"solved": 2, "scored": 6, "rate": 0.333}},
        "adapter": {"id": "batch-a-202", "summary": {"solved": 4, "scored": 6, "rate": 0.667}},
    }), encoding="utf-8")
    env["state"].monitor_job = str(m4_run)

    # 1. LLM Suite not running
    env["mp"].setattr(taskscores_page, "get_suite_client", lambda: _FakeSuiteClient(running=False))
    async with simulate() as user:
        await user.open("/compare")
        user.find(kind=ui.tab, content="Task scores").click()
        await user.should_see("LLM Suite is not running", retries=50)
        start_btn = user.find(marker="ts-start").elements.pop()
        assert not start_btn.enabled
        # Refused comparison shows its refusal reason and separate cards
        await user.should_see("Context length mismatch: base used 8192, adapter used 16384.")
        await user.should_see("batch-b-201")
        # Finished comparison shows both scoreboards side by side with per-family rows
        await user.should_see("batch-base-101")
        await user.should_see("batch-lora-102")
        await user.should_see("5 / 6")
        await user.should_see("83.3%")
        await user.should_see("crackme")

    # 2. LLM Suite running: Start runs the fake taskscores background job
    env["mp"].setattr(taskscores_page, "get_suite_client", lambda: _FakeSuiteClient(running=True))
    async with simulate() as user:
        await user.open("/compare")
        user.find(kind=ui.tab, content="Task scores").click()
        await user.should_see("LLM Suite connected (1 models, 1 sets)", retries=50)
        start_btn = user.find(marker="ts-start").elements.pop()
        assert start_btn.enabled
        user.find(marker="ts-start").click()
        assert await wait_until(lambda: env["state"].taskscores.current_job_dir() is not None)
        assert await wait_until(lambda: not env["state"].taskscores.is_running())
