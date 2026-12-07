"""M3: the WebUI for two cards: the `gpus` form fields and their config errors, nvidia-smi parsing, the Train page's
GPUs card and per-card fit rows, the Monitor's per-card table and balance line, the Data page's step shape.

The pages are built by NiceGUI's user simulation (no browser, no GPU); the runs they show are written by
tests/webui_fake_trainer.py, which describes one card, two copies, a split or a 0.1.0 run (FAKE_SHAPE)."""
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
from rulzllm.webui import data_page, jobs, monitor_page, runconfig, state, train_page

pytest.importorskip("nicegui.testing.user_simulation")
from nicegui import core, ui  # noqa: E402
from nicegui.testing.user_simulation import user_simulation  # noqa: E402

MAIN = Path(__file__).with_name("webui_sim_main.py")
FAKE = str(Path(__file__).with_name("webui_fake_trainer.py"))
CARDS = [{"index": 0, "name": "RTX 5060 Ti", "gb": 15.9, "free_gb": 15.1},
         {"index": 1, "name": "RTX 4060 Ti", "gb": 15.6, "free_gb": 14.9}]


def filled(**over):
    form = runconfig.form_defaults("C:/out")
    form.update(name="my-run", model_path="Qwen/Qwen3-8B", sources=[{"path": "C:/d/train.jsonl", "kind": "re"}])
    form.update(over)
    return form


def fake_status(shape, tmp_path, mode="quick"):
    """What the fake trainer writes for `shape` (one | two_copies | split | old): the run folder's status.json."""
    run = tmp_path / f"run-{shape}-{mode}"
    run.mkdir(parents=True, exist_ok=True)
    env = {**__import__("os").environ, "FAKE_SHAPE": shape}
    subprocess.run([sys.executable, FAKE, str(run), mode], env=env, check=True, timeout=60)
    return run, json.loads((run / "status.json").read_text(encoding="utf-8")) if (run / "status.json").exists() else None


# --------------------------------------------------------------------------------------------------------------------
# runconfig: the gpus section
# --------------------------------------------------------------------------------------------------------------------

def test_defaults_are_one_card_and_the_config_keeps_gpus_out_of_the_form_until_chosen(tmp_path):
    res = runconfig.build(filled(), tmp_path / "r")
    assert res.ok, res.problem
    assert rcfg.to_dict(res.cfg)["gpus"] == {"mode": "one", "devices": [0], "balance": "auto", "split_plan": ""}


def test_two_copies_and_split_round_trip_through_config_and_the_form(tmp_path):
    for mode, extra in (("two_copies", {"gpu_second": 1, "gpu_balance": "even"}),
                        ("split", {"gpu_split_plan": "cuda:0=0-17;cuda:1=18-39", "gpu_primary": 1, "gpu_second": 0})):
        form = filled(gpu_mode=mode, **extra)
        res = runconfig.build(form, tmp_path / mode)
        assert res.ok, res.problem
        g = res.cfg.gpus
        assert g.mode == mode and g.devices == [form["gpu_primary"], form["gpu_second"]]
        back = runconfig.form_from_dict(yaml.safe_load(runconfig.to_yaml(res.raw)), "C:/out")
        for key in ("gpu_mode", "gpu_primary", "gpu_second", "gpu_balance", "gpu_split_plan"):
            assert back[key] == form[key], key
        path = tmp_path / f"{mode}.yaml"
        path.write_text(runconfig.to_yaml(res.raw), encoding="utf-8")
        assert rcfg.to_dict(rcfg.load(path)) == rcfg.to_dict(res.cfg)


def test_a_0_1_0_config_without_gpus_loads_as_one_card():
    raw = {"name": "old", "output_dir": "C:/out/old", "model": {"path": "Qwen/Qwen3-8B"}, "data": {"sources": [{"path": "C:/a.jsonl"}]}}
    form = runconfig.form_from_dict(raw, "C:/out")
    assert (form["gpu_mode"], form["gpu_primary"], form["gpu_second"]) == ("one", 0, None)


def test_the_split_plan_is_only_sent_for_split(tmp_path):
    res = runconfig.build(filled(gpu_mode="two_copies", gpu_second=1, gpu_split_plan="cuda:0=0-17;cuda:1=18-39"),
                          tmp_path / "x")
    assert res.ok, res.problem  # the hidden field's old text does not make a Two copies run refused
    assert res.cfg.gpus.split_plan == ""


@pytest.mark.parametrize("over, text, field", [
    ({"gpu_mode": "two_copies", "gpu_second": None}, "needs two cards", "gpu_second"),
    ({"gpu_mode": "two_copies", "gpu_second": 0}, "lists a card twice", "gpu_second"),
    ({"gpu_mode": "split", "gpu_second": 1, "block_swap": 2}, "does not combine with memory.block_swap", "block_swap"),
    ({"gpu_mode": "two_copies", "gpu_second": 1, "gpu_balance": "grow"}, "gpus.balance must be one of", "gpu_balance"),
    ({"gpu_mode": "bogus"}, "gpus.mode must be one of", "gpu_mode"),
    ({"gpu_primary": -1}, "gpus.devices must be a list", "gpu_primary"),
])
def test_gpu_refusals_name_the_gpu_field(tmp_path, over, text, field):
    res = runconfig.build(filled(**over), tmp_path / "x")
    assert not res.ok
    assert text in res.problem.message
    assert res.problem.field == field


def test_a_gpu_field_that_is_no_number_is_named():
    res = runconfig.build(filled(gpu_primary="abc"), "C:/x")
    assert not res.ok and res.problem.field == "gpu_primary"


# --------------------------------------------------------------------------------------------------------------------
# detect_gpus
# --------------------------------------------------------------------------------------------------------------------

SMI_TWO = "0, NVIDIA GeForce RTX 5060 Ti, 16311, 15100\n1, NVIDIA GeForce RTX 4060 Ti, 16380, 14900\n"


def fake_smi(monkeypatch, output, *, found=True, fail=False):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(state.shutil, "which", lambda name: "nvidia-smi" if found else None)

    def run(cmd, **kw):
        if fail:
            raise subprocess.CalledProcessError(1, cmd)
        assert "index,name,memory.total,memory.free" in cmd[1]
        return subprocess.CompletedProcess(cmd, 0, stdout=output, stderr="")
    monkeypatch.setattr(state.subprocess, "run", run)


def test_detect_gpus_lists_every_card_with_total_and_free_memory(monkeypatch):
    fake_smi(monkeypatch, SMI_TWO)
    cards = state.detect_gpus()
    assert [(c["index"], c["name"]) for c in cards] == [(0, "NVIDIA GeForce RTX 5060 Ti"), (1, "NVIDIA GeForce RTX 4060 Ti")]
    assert cards[0]["gb"] == pytest.approx(16311 / 1024) and cards[1]["free_gb"] == pytest.approx(14900 / 1024)
    assert state.card_option_text(cards[1]) == "GPU 1: NVIDIA GeForce RTX 4060 Ti, 14.6 of 16.0 GiB free"


def test_detect_gpus_gives_nothing_without_cards_or_nvidia_smi(monkeypatch):
    fake_smi(monkeypatch, "")
    assert state.detect_gpus() == []
    fake_smi(monkeypatch, SMI_TWO, found=False)
    assert state.detect_gpus() == []
    fake_smi(monkeypatch, SMI_TWO, fail=True)
    assert state.detect_gpus() == []
    fake_smi(monkeypatch, SMI_TWO)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")  # the tests and CPU-only runs
    assert state.detect_gpus() == []


def test_parse_gpu_list_skips_bad_lines_and_keeps_commas_in_names():
    cards = state.parse_gpu_list("garbage\n0, NVIDIA RTX A, B, 8192, 4096\n1, X, notanumber, 1\n")
    assert len(cards) == 1 and cards[0]["name"] == "NVIDIA RTX A, B" and cards[0]["gb"] == 8.0


def test_the_state_reads_the_cards_once_and_again_on_request(monkeypatch):
    calls = []
    monkeypatch.setattr(state, "detect_gpus", lambda: calls.append(1) or list(CARDS))
    st = state.AppState()
    assert st.get_gpus() == CARDS and st.get_gpus() == CARDS and len(calls) == 1
    st.get_gpus(refresh=True)
    assert len(calls) == 2


# --------------------------------------------------------------------------------------------------------------------
# Train page helpers
# --------------------------------------------------------------------------------------------------------------------

def test_two_card_modes_are_disabled_with_the_reason_when_fewer_than_two_cards_are_visible():
    labels, disabled, reason = train_page.mode_choices_state(1)
    assert disabled == {"two_copies", "split", "train_helper"} and "one card" in reason
    assert labels["one"] == "One card" and "needs two cards" in labels["two_copies"]
    assert "needs two cards" in labels["train_helper"]
    assert "no card" in train_page.mode_choices_state(0)[2]
    labels, disabled, reason = train_page.mode_choices_state(2)
    assert disabled == set() and reason == "" and labels == runconfig.GPU_MODE_CHOICES
    assert train_page.mode_choices_state(0, loaded=False)[1] == set()  # not looked up yet: nothing is refused


def test_card_pickers_show_free_memory_and_keep_a_choice_nvidia_smi_did_not_list():
    opts = train_page.picker_options(CARDS, [1, 3])
    assert opts[0] == "GPU 0: RTX 5060 Ti, 15.1 of 15.9 GiB free" and opts[3] == "GPU 3 (not found)"
    assert train_page.picker_options([], [0], loaded=False) == {0: "GPU 0"}


def test_samples_hint_uses_the_data_check_when_there_is_one_else_the_trainers_warning():
    form = filled(gpu_mode="two_copies", tokens_per_step=16384, max_tokens=16384)
    hint = train_page.samples_hint(form)
    assert hint["warn"] and "most steps hold one sample" in hint["lines"][0]
    assert "32,768 or 65,536" in hint["lines"][1] and "for a new run" in hint["lines"][1].lower() \
        and "resume refuses" in hint["lines"][1]
    shape = {"steps": 141, "samples_per_step_mean": 1.0, "one_sample_steps": 141}
    lines = train_page.samples_hint(form, shape)["lines"]
    assert lines[0] == "From the last data check: 141 steps, 1.0 samples a step on average, 141 steps hold a single sample."
    ok = train_page.samples_hint(filled(gpu_mode="two_copies", tokens_per_step=32768, max_tokens=16384))
    assert not ok["warn"] and "at least two full-length samples" in ok["lines"][0]
    assert train_page.samples_hint(filled(gpu_mode="split")) is None
    assert train_page.samples_hint(filled(gpu_mode="two_copies", tokens_per_step="x")) is None


def test_layer_ranges_compress_a_card_per_layer_list():
    assert train_page.layer_ranges([0] * 18 + [1] * 22) == "GPU 0: layers 0-17; GPU 1: layers 18-39"
    assert train_page.layer_ranges([0, 1]) == "GPU 0: layers 0; GPU 1: layers 1"
    assert train_page.layer_ranges("cuda:0=0-17;cuda:1=18-39") == "cuda:0=0-17;cuda:1=18-39"


def test_the_plan_summary_has_one_row_per_card_and_the_suggested_mode(tmp_path):
    run, _ = fake_status("two_copies", tmp_path, "plan")  # plan mode prints to stdout: run it for the text
    out = subprocess.run([sys.executable, FAKE, str(run), "plan"], capture_output=True, text=True,
                         env={**__import__("os").environ, "FAKE_SHAPE": "two_copies"}, check=True).stdout
    plan = json.loads(out)
    s = train_page.plan_summary(plan, "int8")
    assert s["fits"] is False  # the second card does not fit
    assert [c["label"] for c in s["cards"]] == ["GPU 0", "GPU 1"] and [c["fits"] for c in s["cards"]] == [True, False]
    assert "15.1 GiB free" in s["cards"][0]["text"] and "13.5 GiB needed" in s["cards"][0]["text"]
    assert s["suggestion"].startswith("Suggestion: Split model, int8 at 16,384 tokens")
    assert ("Mode", "Two copies") in s["rows"]
    legacy = [r for r in s["rows"] if r[0].startswith("Card ")]
    assert not legacy  # the old per-format card rows give way to the per-card ones


def test_a_split_plan_shows_the_layers_of_each_card():
    plan = {"ok": True, "mode": "split", "base_format": "int8", "per_format": {"int8": {"fits_one_card": False}},
            "per_card": [{"index": 0, "name": "A", "free_gb": 15, "fits": True, "card_gb_estimate": 12, "layers": "0-17"},
                         {"index": 1, "name": "B", "free_gb": 15, "fits": True, "card_gb_estimate": 12,
                          "layers": "18-39"}],
            "assignment": [0] * 18 + [1] * 22, "warnings": ["w"]}
    s = train_page.plan_summary(plan, "int8")
    assert s["fits"] is True
    assert ("Layers on each card", "GPU 0: layers 0-17; GPU 1: layers 18-39") in s["rows"]
    assert "layers 18-39" in s["cards"][1]["text"] and s["advice"] == ["w"]


def test_a_0_1_0_plan_and_fit_still_summarize():
    plan = {"ok": True, "base_format": "int8", "per_format": {"int8": {"fits_one_card": True}},
            "cards": [{"index": 0, "name": "A", "total_gb": 16, "free_gb": 15, "fits": {"int8": True}}]}
    s = train_page.plan_summary(plan, "int8")
    assert s["fits"] is True and s["cards"] == [] and any(r[0] == "Card 0" for r in s["rows"])
    fit = train_page.fit_summary({"fits": True, "peak_gb": 12.6, "capacity_gb": 14.8, "kept_blocks": 1})
    assert fit["cards"] == [] and fit["mode"] == "" and fit["allocated"] == "12.6 of 14.8 GiB"


def test_the_fit_summary_has_one_row_per_card(tmp_path):
    run, _ = fake_status("split", tmp_path, "fit")
    fit = json.loads((run / "fit.json").read_text(encoding="utf-8"))
    s = train_page.fit_summary(fit)
    assert s["mode"] == "Split model" and s["allocated"] == "13.9 of 14.8 GiB"
    assert [c["label"] for c in s["cards"]] == ["GPU 0", "GPU 1"] and all(c["fits"] for c in s["cards"])
    assert "peak 12.6 of 14.8 GiB" in s["cards"][0]["text"] and "layers 0-17" in s["cards"][0]["text"]
    assert "0.9 GiB to spare" in s["cards"][1]["text"] and "1 layer kept" in s["cards"][1]["text"]


# --------------------------------------------------------------------------------------------------------------------
# Monitor helpers
# --------------------------------------------------------------------------------------------------------------------

def test_the_balance_line_names_the_share_and_the_card_that_waits(tmp_path):
    _, status = fake_status("two_copies", tmp_path)
    lines = monitor_page.balance_lines(status)
    assert lines[0] == "GPU 0 takes 58% of the tokens; GPU 1 waits 2.1 s a step"
    assert lines[1] == "Shares follow the measured speeds: GPU 0 1,338 tokens/s, GPU 1 1,138 tokens/s (decided at step 25)."


def test_the_balance_line_edge_cases():
    base = {"gpus": {"mode": "two_copies", "balance": "auto"}}
    even = {**base, "cards": [{"index": 0, "step_tokens": 100, "waited_seconds": 0.0},
                              {"index": 1, "step_tokens": 100, "waited_seconds": 0.01}]}
    assert monitor_page.balance_lines(even) == ["GPU 0 takes 50% of the tokens; neither card waits"]
    slow = {**base, "cards": [{"index": 0, "step_tokens": 10, "waited_seconds": 3.0},
                              {"index": 1, "step_tokens": 30, "waited_seconds": 0.0}]}
    assert monitor_page.balance_lines(slow)[0] == "GPU 1 takes 75% of the tokens; GPU 0 waits 3.0 s a step"
    from_shares = {**base, "cards": [{"index": 0}, {"index": 1}], "balance": {"shares": [30, 70]}}
    assert monitor_page.balance_lines(from_shares) == ["GPU 1 takes 70% of the tokens"]
    forced = {**base, "gpus": {"mode": "two_copies", "balance": "even"}, "cards": even["cards"]}
    assert monitor_page.balance_lines(forced)[1] == "Balance is even: both cards are given equal shares."
    assert monitor_page.balance_lines({"gpus": {"mode": "split"}, "cards": even["cards"]}) == []
    assert monitor_page.balance_lines({"gpus": {"mode": "two_copies"}, "cards": [{"index": 0}]}) == []
    assert monitor_page.balance_lines(None) == [] and monitor_page.balance_lines({}) == []


def test_the_card_table_has_a_row_per_card_and_dashes_for_missing_fields(tmp_path):
    _, status = fake_status("two_copies", tmp_path)
    rows = monitor_page.card_table(status)
    assert [r["Card"] for r in rows] == ["GPU 0 Fake RTX 5060 Ti", "GPU 1 Fake RTX 4060 Ti"]
    assert [r["Role"] for r in rows] == ["Primary", "Copy"]
    assert rows[0]["Last step"] == "19,000 tokens, 2 samples" and rows[1]["Last step"] == "13,768 tokens, 1 sample"
    assert rows[1]["Waited"] == "2.1 s" and rows[0]["Peak memory"] == "12.6 of 14.8 GiB"
    assert rows[0]["Kept layers"] == "3" and rows[0]["Tokens per second"] == "1338"
    split = monitor_page.card_table(fake_status("split", tmp_path)[1])
    assert [r["Layers"] for r in split] == ["0-17", "18-39"] and split[0]["Role"] == "Split part"
    sparse = monitor_page.card_table({"cards": [{"index": 0}, "junk"]})
    assert len(sparse) == 1 and sparse[0]["Last step"] == "-" and sparse[0]["Peak memory"] == "-"
    assert monitor_page.card_table({"state": "done"}) == [] and monitor_page.card_table(None) == []


def test_memory_lines_say_fullest_card_for_a_two_card_run(tmp_path):
    _, two = fake_status("two_copies", tmp_path)
    assert monitor_page.memory_lines(two)[0][0] == "Peak allocated (fullest card)"
    _, one = fake_status("one", tmp_path)
    assert monitor_page.memory_lines(one)[0][0] == "Peak allocated"


def test_the_step_shape_is_found_at_the_top_of_the_report_or_under_total():
    shape = {"steps": 3, "samples_per_step_mean": 1.5, "one_sample_steps": 1}
    assert data_page.step_shape_of({"step_shape": shape}) == shape
    assert data_page.step_shape_of({"total": {"step_shape": shape}}) == shape
    assert data_page.step_shape_of({"total": {}}) is None and data_page.step_shape_of(None) is None
    assert data_page.step_shape_lines({"warning": "w"}) == []


# --------------------------------------------------------------------------------------------------------------------
# The pages, built with NiceGUI's user simulation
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


def tool_cmd(mode):
    return lambda cfg, work_dir, **kw: [sys.executable, FAKE, str(work_dir), mode]


@pytest.fixture
def env(tmp_path, monkeypatch, caplog):
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    monkeypatch.setenv("RULZLLM_APP_DIR", str(app_dir))
    monkeypatch.setenv("APPDATA", str(tmp_path / "Roaming"))
    st = state.reset()
    st.gpu, st.gpu_loaded = None, True
    st.gpus, st.gpus_loaded = list(CARDS), True
    st.fit = jobs.FitCheckJob(folder=app_dir, cwd=tmp_path, command=tool_cmd("fit"))
    st.prep = jobs.DataCheckJob(folder=app_dir, cwd=tmp_path, command=tool_cmd("report"))
    st.plan = jobs.FitPlanJob(folder=app_dir, cwd=tmp_path, command=tool_cmd("plan"))
    jobs.link_jobs(st.jobs, st.fit, st.export)
    st.form.update(name="x", model_path="Qwen/Qwen3-8B", sources=[{"path": "C:/d/train.jsonl", "kind": "re"}])
    caplog.set_level(logging.ERROR)
    yield {"state": st, "app": app_dir, "out": app_dir / "output", "tmp": tmp_path, "mp": monkeypatch}
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert not errors, errors


def show_run(env, shape):
    """Put a finished fake run of `shape` in the output folder and point the Monitor at it."""
    run = env["out"] / f"run-{shape}"
    run.mkdir(parents=True)
    subprocess.run([sys.executable, FAKE, str(run), "quick"], env={**__import__("os").environ, "FAKE_SHAPE": shape},
                   check=True, timeout=60)
    env["state"].monitor_job = str(run)
    return run


@pytest.mark.anyio
async def test_monitor_shows_the_card_table_and_the_balance_line_for_two_copies(env):
    show_run(env, "two_copies")
    async with simulate() as user:
        await user.open("/monitor")
        await user.should_see("GPU 0 takes 58% of the tokens; GPU 1 waits 2.1 s a step")
        await user.should_see("Mode: Two copies")
        await user.should_see("GPU 1 Fake RTX 4060 Ti")
        await user.should_see("13,768 tokens, 1 sample")
        await user.should_see("Peak allocated (fullest card)")


@pytest.mark.anyio
async def test_monitor_shows_the_layers_of_a_split_run_and_no_balance_line(env):
    show_run(env, "split")
    async with simulate() as user:
        await user.open("/monitor")
        await user.should_see("Mode: Split model")
        await user.should_see("18-39")
        await user.should_see("Split part")
        with pytest.raises(AssertionError):
            await user.should_see("of the tokens")


@pytest.mark.anyio
@pytest.mark.parametrize("shape", ["one", "old"])
async def test_monitor_hides_the_card_table_for_one_card_and_0_1_0_runs(env, shape):
    show_run(env, shape)
    async with simulate() as user:
        await user.open("/monitor")
        await user.should_see("Step 10 of 10")
        for text in ("One row per card", "Mode: "):
            with pytest.raises(AssertionError):
                await user.should_see(text)


@pytest.mark.anyio
async def test_train_page_offers_both_cards_and_hints_at_the_step_size(env):
    st = env["state"]
    st.form.update(gpu_mode="two_copies", gpu_second=None, tokens_per_step=16384, max_tokens=16384)
    async with simulate() as user:
        await user.open("/train")
        await user.should_see("Each card holds the whole model and trains its share of every step.")
        await user.should_see("most steps hold one sample, so the second card waits")
        await user.should_see("32,768 or 65,536")
        assert st.form["gpu_second"] == 1  # the page picks the other card
        mode = [e for e in user.find(kind=ui.select).elements if e.props.get("label") == "Mode"][0]
        assert not any(o.get("disable") for o in mode.props["options"])
        second = [e for e in user.find(kind=ui.select).elements if e.props.get("label") == "Second card"][0]
        assert "GPU 1: RTX 4060 Ti, 14.9 of 15.6 GiB free" in second.options.values()
    res = runconfig.build(st.form, env["out"] / "x")
    assert res.ok and res.cfg.gpus.devices == [0, 1]


@pytest.mark.anyio
async def test_train_page_disables_the_two_card_modes_with_one_card(env):
    st = env["state"]
    st.gpus = CARDS[:1]
    async with simulate() as user:
        await user.open("/train")
        await user.should_see("Two copies, Split model and Train + helper need two GPUs; this PC shows one card.")
        mode = [e for e in user.find(kind=ui.select).elements if e.props.get("label") == "Mode"][0]
        disabled = {o["value"] for o in mode.props["options"] if o.get("disable")}
        assert len(disabled) == 3 and len(mode.props["options"]) == 4
        labels = [o["label"] for o in mode.props["options"]]
        assert labels[0] == "One card" and all("needs two cards" in lab for lab in labels[1:])


@pytest.mark.anyio
async def test_train_page_with_a_saved_two_card_choice_and_one_card_says_so(env):
    st = env["state"]
    st.gpus = CARDS[:1]
    st.form.update(gpu_mode="split", gpu_second=1)
    async with simulate() as user:
        await user.open("/train")
        await user.should_see("The saved choice cannot run here; pick One card.")


@pytest.mark.anyio
async def test_train_page_refuses_two_copies_without_a_second_card_next_to_the_field(env):
    st = env["state"]
    st.gpus = CARDS[:1]
    st.form.update(gpu_mode="two_copies", gpu_second=None)
    async with simulate() as user:
        await user.open("/train")
        user.find(kind=ui.button, content="Start training").click()
        await user.should_see("needs two cards")
    assert st.jobs.current_job_dir() is None


@pytest.mark.anyio
@pytest.mark.parametrize("shape, text", [("two_copies", "Estimated not to fit"), ("split", "Layers on each card"),
                                         ("old", "Estimated to fit")])
async def test_train_page_shows_the_planner_estimate_per_card(env, shape, text):
    env["mp"].setenv("FAKE_SHAPE", shape)
    async with simulate() as user:
        await user.open("/train")
        user.find(kind=ui.button, content="Estimate fit").click()
        await user.should_see(text, retries=100)
        if shape == "two_copies":
            await user.should_see("GPU 1 Fake RTX 4060 Ti")
            await user.should_see("Suggestion: Split model, int8 at 16,384 tokens")
        if shape == "split":
            await user.should_see("GPU 0: layers 0-17; GPU 1: layers 18-39")


@pytest.mark.anyio
@pytest.mark.parametrize("shape", ["two_copies", "split", "old"])
async def test_train_page_shows_the_fit_check_per_card(env, shape):
    env["mp"].setenv("FAKE_SHAPE", shape)
    async with simulate() as user:
        await user.open("/train")
        user.find(kind=ui.button, content="Check fit on the GPU").click()
        await user.should_see("Fits with 2.2 GiB to spare.", retries=100) if shape == "old" else \
            await user.should_see("Each card (the figures above are the fullest card's)", retries=100)
        if shape == "split":
            await user.should_see("layers 18-39")


@pytest.mark.anyio
@pytest.mark.parametrize("shape", ["two_copies", "old"])
async def test_data_page_shows_the_step_shape_when_the_report_has_it(env, shape):
    env["mp"].setenv("FAKE_SHAPE", shape)
    async with simulate() as user:
        await user.open("/data")
        user.find(kind=ui.button, content="Check data").click()
        await user.should_see("Assistant turns", retries=100)
        if shape == "old":
            with pytest.raises(AssertionError):
                await user.should_see("One-sample steps")
        else:
            await user.should_see("One-sample steps")
            await user.should_see("Most steps hold one sample, so a second card would wait.")
            await user.should_see("141")


# --------------------------------------------------------------------------------------------------------------------
# Review fixes: positions vs GPU numbers, the verdict in the plan's mode, the hint from the data check
# --------------------------------------------------------------------------------------------------------------------

def test_layer_ranges_map_positions_to_gpu_numbers_through_devices():
    assignment = [0] * 18 + [1] * 22  # positions in gpus.devices: 0 = the primary
    assert train_page.layer_ranges(assignment, [1, 0]) == "GPU 1: layers 0-17; GPU 0: layers 18-39"
    assert train_page.layer_ranges(assignment, [0, 1]) == "GPU 0: layers 0-17; GPU 1: layers 18-39"
    assert train_page.layer_ranges(assignment) == "GPU 0: layers 0-17; GPU 1: layers 18-39"  # an older plan
    plan = {"ok": True, "mode": "split", "devices": [1, 0], "base_format": "int8",
            "per_format": {"int8": {"fits_one_card": False, "fits_mode": True}},
            "per_card": [{"index": 1, "name": "A", "free_gb": 15, "fits": True, "layers": "0-17"},
                         {"index": 0, "name": "B", "free_gb": 15, "fits": True, "layers": "18-39"}],
            "assignment": assignment}
    s = train_page.plan_summary(plan, "int8")
    assert ("Layers on each card", "GPU 1: layers 0-17; GPU 0: layers 18-39") in s["rows"]
    assert [c["label"] for c in s["cards"]] == ["GPU 1", "GPU 0"]  # the rows agree with the ranges


def test_the_format_row_and_verdict_follow_fits_mode_and_fall_back_to_fits_one_card():
    plan = {"ok": True, "mode": "split", "base_format": "int8",
            "per_format": {"int8": {"weights_gb": 8, "fits_one_card": False, "fits_mode": True},
                           "bf16": {"weights_gb": 15, "fits_one_card": True, "fits_mode": False}}}
    rows = dict(train_page.plan_summary(plan, "int8")["rows"])
    assert rows["int8"].endswith("fits in Split model") and rows["bf16"].endswith("does not fit in Split model")
    assert train_page.plan_summary(plan, "int8")["fits"] is True
    assert train_page.plan_summary(plan, "bf16")["fits"] is False  # no per_card rows: the format's own verdict
    old = {"ok": True, "base_format": "int8", "per_format": {"int8": {"fits_one_card": True}}}
    s = train_page.plan_summary(old, "int8")
    assert s["fits"] is True and dict(s["rows"])["int8"].endswith(": fits")
    one = {**plan, "mode": "one"}
    assert dict(train_page.plan_summary(one, "int8")["rows"])["int8"].endswith(": fits")  # no mode label for one card


def test_the_hint_follows_the_data_checks_step_shape_when_there_is_one():
    form = filled(gpu_mode="two_copies", tokens_per_step=16384, max_tokens=16384)  # the bound alone would warn
    shorter = {"steps": 100, "samples_per_step_mean": 2.4, "one_sample_steps": 3}
    hint = train_page.samples_hint(form, shorter)
    assert not hint["warn"]
    text = " ".join(hint["lines"])
    assert "most steps hold one sample" not in text and "3 steps hold a single sample" in text
    assert "last step with a remainder can still hold one sample" in text
    warned = {"steps": 141, "samples_per_step_mean": 1.0, "one_sample_steps": 141, "warning": "Most steps hold one."}
    hint = train_page.samples_hint(filled(gpu_mode="two_copies", tokens_per_step=40000, max_tokens=16384), warned)
    assert hint["warn"] and "Most steps hold one." in hint["lines"] and "32,768 or 65,536" in " ".join(hint["lines"])
    # no warning text, but nearly every step holds one sample: the numbers decide
    assert train_page.samples_hint(form, {"steps": 10, "one_sample_steps": 9})["warn"]
    # without a data check the config's own warning decides, and the quiet sentence promises no more than it knows
    assert train_page.samples_hint(form)["warn"]
    quiet = train_page.samples_hint(filled(gpu_mode="two_copies", tokens_per_step=40000, max_tokens=16384))
    assert not quiet["warn"] and "can still hold one sample" in quiet["lines"][0]
