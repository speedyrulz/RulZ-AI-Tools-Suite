"""The two-card pages against what the REAL code writes (CPU, tiny random Qwen3, no GPU, no network): status.json and a
checkpoint from rulzllm.train.run in two_copies and split mode on two "cards" that are both the CPU, fit.json from the
real fit_check, plan.json from the real rulzllm.fitplan.estimate with fake nvidia-smi cards, report.json from the
real rulzllm.prepare. The pages' helpers and NiceGUI's user simulation read those files, so a reader that does not
match a writer (nulls, key names, card numbers) shows up here and not on a rented box."""
import asyncio
import json
import logging
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

pytest.importorskip("nicegui.testing.user_simulation")
from conftest import make_re_sample, write_jsonl  # noqa: E402
from nicegui import core, ui  # noqa: E402
from nicegui.testing.user_simulation import user_simulation  # noqa: E402
from test_train_split import _save_tiny  # noqa: E402
from test_train_support import make_cfg, write_cfg  # noqa: E402

from rulzllm import checkpoint as ckptio  # noqa: E402
from rulzllm import fitplan, prepare, train  # noqa: E402
from rulzllm.webui import data_page, jobs, monitor_page, state, train_page  # noqa: E402

CPU2 = ["cpu", "cpu"]
MAIN = Path(__file__).with_name("webui_sim_main.py")
SMI = [{"index": 0, "name": "Card 0", "total_gb": 16.0, "used_gb": 0.9, "free_gb": 15.1},
       {"index": 1, "name": "Card 1", "total_gb": 16.0, "used_gb": 1.1, "free_gb": 14.9}]
QWEN3_14B = {"model_type": "qwen3", "hidden_size": 5120, "intermediate_size": 17408, "num_hidden_layers": 40,
             "num_attention_heads": 40, "num_key_value_heads": 8, "head_dim": 128, "vocab_size": 151936,
             "tie_word_embeddings": False, "torch_dtype": "bfloat16"}
GPUS = {"one": {"mode": "one", "devices": [0]}, "two_copies": {"mode": "two_copies", "devices": [1, 0]},
        "split": {"mode": "split", "devices": [1, 0]}}


@pytest.fixture(scope="module")
def real(tmp_path_factory, tiny_tokenizer):
    """Every file the pages read, written by the real code: runs, fit checks, plans and a data report."""
    root = tmp_path_factory.mktemp("real_gpus")
    model = _save_tiny(root / "model", tiny_tokenizer)  # 4 layers, two per card
    data = write_jsonl(root / "train.jsonl", [make_re_sample(f"s1-keygen-{i:03d}", turns=2 + i % 3) for i in range(12)])
    out: dict = {"root": root}
    for mode in ("two_copies", "split"):
        job = root / f"run-{mode}"
        cfg = make_cfg(job, model, data, gpus={"mode": mode, "devices": [0, 1]},
                       train={"max_steps": 3, "eval_every": 0, "save_every": 3, "tokens_per_step": 4096})
        train.run(cfg, devices=CPU2)
        out[f"run_{mode}"] = job
        fit = train.fit_check(make_cfg(root / f"fit-{mode}", model, data, gpus={"mode": mode, "devices": [0, 1]}),
                              devices=CPU2)
        out[f"fit_{mode}"] = fit
    job = root / "run-one"
    train.run(make_cfg(job, model, data, train={"max_steps": 2, "eval_every": 0}), devices=["cpu"])
    out["run_one"] = job
    for mode, devices in ((k, v["devices"]) for k, v in GPUS.items()):
        cfg = make_cfg(root / f"plan-{mode}", model, data, gpus={"mode": mode, "devices": devices, "balance": "auto"})
        cfg.model.path = "Qwen/Qwen3-14B"
        cfg.model.base_format = "int8"
        cfg.data.max_tokens = 16384
        out[f"plan_{mode}"] = json.loads(json.dumps(fitplan.estimate(cfg, cards=SMI, model=(QWEN3_14B, None, "config"))))
    cfg = make_cfg(root / "prep", model, data, train={"tokens_per_step": 4096}, gpus={"mode": "two_copies", "devices": [0, 1]})
    yaml_path = write_cfg(root / "prep.yaml", cfg)
    report = root / "report.json"
    assert prepare.main([str(yaml_path), "--out", str(report)]) == 0
    out["report"] = json.loads(report.read_text(encoding="utf-8"))
    out["model"], out["data"] = model, data
    return out


def status_of(real, mode):
    return json.loads((real[f"run_{mode}"] / "status.json").read_text(encoding="utf-8"))


def plan_json(real, mode, tmp):
    path = tmp / f"plan-{mode}.json"
    path.write_text(json.dumps(real[f"plan_{mode}"]), encoding="utf-8")
    return path


# --------------------------------------------------------------------------------------------------------------------
# The pages' helpers on the real files
# --------------------------------------------------------------------------------------------------------------------

def test_real_two_copies_status_gives_a_card_table_and_a_balance_line(real):
    st = status_of(real, "two_copies")
    rows = monitor_page.card_table(st)
    assert [r["Card"] for r in rows] == ["Card 1", "Card 2"]  # a CPU run has no GPU numbers: positions
    assert [r["Role"] for r in rows] == ["Primary", "Copy"] and [r["Layers"] for r in rows] == ["all", "all"]
    for r, c in zip(rows, st["cards"]):
        assert r["Last step"] == f"{c['step_tokens']:,} tokens, {c['step_samples']} samples"
        assert r["Tokens per second"] == f"{c['tokens_per_s']:.0f}" and r["Step time"] == f"{c['step_seconds']:.1f} s"
        assert r["Peak memory"] == "-" and r["Kept layers"] == "0"  # nulls on the CPU: dashes, no crash
    lines = monitor_page.balance_lines(st)
    tokens = [c["step_tokens"] for c in st["cards"]]
    assert lines[0].startswith(f"Card 1 takes {tokens[0] / sum(tokens) * 100:.0f}% of the tokens")
    assert len(lines) == 1  # balance.speeds is null until the balancer has decided: no speeds line
    assert st["balance"]["speeds"] is None


def test_real_split_and_one_card_status(real):
    sp = status_of(real, "split")
    assert "balance" not in sp and sp["cards"][0]["predicted_seconds"] is None
    rows = monitor_page.card_table(sp)
    assert [r["Layers"] for r in rows] == ["0-1", "2-3"] and [r["Role"] for r in rows] == ["Split part"] * 2
    assert [r["Waited"] for r in rows] == ["-", "-"]  # waited_seconds is null in a split
    assert monitor_page.balance_lines(sp) == []
    one = status_of(real, "one")
    assert one["gpus"]["mode"] == "one" and "balance" not in one and len(one["cards"]) == 1
    assert len(monitor_page.card_table(one)) == 1 and monitor_page.balance_lines(one) == []
    assert monitor_page.gpus_title(sp) == "Split model" and monitor_page.gpus_title(one) == "One card"


def test_real_fit_checks_give_one_row_per_card(real):
    two = train_page.fit_summary(real["fit_two_copies"])
    assert two["mode"] == "Two copies" and two["fits"] is True and two["allocated"] == "-"
    assert [c["label"] for c in two["cards"]] == ["Card 1", "Card 2"] and all(c["fits"] for c in two["cards"])
    assert all("0 layers kept" in c["text"] and " s a step" in c["text"] for c in two["cards"])
    sp = train_page.fit_summary(real["fit_split"])
    assert sp["mode"] == "Split model" and [c["text"].count("layers 0-1") for c in sp["cards"]] == [1, 0]
    assert "layers 2-3" in sp["cards"][1]["text"]


def test_real_plans_show_the_cards_in_gpus_devices_order(real):
    one = train_page.plan_summary(real["plan_one"], "int8")
    assert one["fits"] is False and [c["label"] for c in one["cards"]] == ["GPU 0"]
    assert one["suggestion"].startswith("Suggestion: 4bit at 8,192 tokens")  # the mode is the same: not named
    two = train_page.plan_summary(real["plan_two_copies"], "int8")
    assert two["fits"] is False and [c["label"] for c in two["cards"]] == ["GPU 1", "GPU 0"]  # devices [1, 0]
    assert two["suggestion"].startswith("Suggestion: Split model, int8 at 16,384 tokens")
    assert any("second card waits" in line for line in two["advice"]) and ("Mode", "Two copies") in two["rows"]
    sp = train_page.plan_summary(real["plan_split"], "int8")
    assert sp["fits"] is True and sp["suggestion"] == "Suggestion: int8 at 16,384 tokens (the config fits as it is)"
    assert ("Layers on each card", "GPU 1: layers 0-14; GPU 0: layers 15-39") in sp["rows"]
    assert [(c["label"], "layers 0-14" in c["text"]) for c in sp["cards"]] == [("GPU 1", True), ("GPU 0", False)]
    assert all(c["fits"] for c in sp["cards"]) and dict(sp["rows"])["int8"].endswith("fits in Split model")
    assert dict(two["rows"])["int8"].endswith("does not fit in Two copies")


def test_real_report_carries_the_step_shape(real):
    shape = data_page.step_shape_of(real["report"])
    assert shape == real["report"]["step_shape"] and shape["steps"] == 3 and shape["warning"] is None
    assert data_page.step_shape_lines(shape) == ["3 steps, 3.7 samples a step on average, 0 steps hold a single sample."]
    form = {"gpu_mode": "two_copies", "tokens_per_step": 4096, "max_tokens": 1024}
    hint = train_page.samples_hint(form, shape)
    assert not hint["warn"] and hint["lines"][0].startswith("From the last data check: 3 steps")


# --------------------------------------------------------------------------------------------------------------------
# The pages in NiceGUI's user simulation, fed the real files
# --------------------------------------------------------------------------------------------------------------------

FAKE = str(Path(__file__).with_name("webui_fake_trainer.py"))


@pytest.fixture
def anyio_backend():
    return "asyncio"


@asynccontextmanager
async def simulate():
    async with user_simulation(main_file=MAIN) as user:
        if not hasattr(core.app.config, "reconnect_timeout"):
            core.app.config.reconnect_timeout = 3.0
        yield user


def replay(src, kind):
    return lambda cfg, work_dir, **kw: [sys.executable, FAKE, str(work_dir), "replay", str(src), kind]


@pytest.fixture
def env(tmp_path, monkeypatch, caplog):
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    monkeypatch.setenv("RULZLLM_APP_DIR", str(app_dir))
    monkeypatch.setenv("APPDATA", str(tmp_path / "Roaming"))
    st = state.reset()
    st.gpu, st.gpu_loaded = None, True
    st.gpus, st.gpus_loaded = [{"index": 0, "name": "Card 0", "gb": 16.0, "free_gb": 15.1},
                               {"index": 1, "name": "Card 1", "gb": 16.0, "free_gb": 14.9}], True
    st.form.update(name="x", model_path="Qwen/Qwen3-8B", sources=[{"path": "C:/d/train.jsonl", "kind": "re"}])
    caplog.set_level(logging.ERROR)
    yield {"state": st, "app": app_dir, "tmp": tmp_path}
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert not errors, errors


@pytest.mark.anyio
@pytest.mark.parametrize("mode", ["two_copies", "split", "one"])
async def test_monitor_shows_the_real_runs(env, real, mode):
    env["state"].monitor_job = str(real[f"run_{mode}"])
    st = status_of(real, mode)
    async with simulate() as user:
        await user.open("/monitor")
        await user.should_see("Step 3 of 3" if mode != "one" else "Step 2 of 2")
        if mode == "one":
            with pytest.raises(AssertionError):
                await user.should_see("One row per card")
            return
        await user.should_see("Card 2")
        if mode == "two_copies":
            tokens = [c["step_tokens"] for c in st["cards"]]
            await user.should_see(f"Card 1 takes {tokens[0] / sum(tokens) * 100:.0f}% of the tokens")
            await user.should_see("Mode: Two copies")
            await user.should_see("Copy")
        else:
            await user.should_see("Mode: Split model")
            await user.should_see("0-1")
            await user.should_see("2-3")
            await user.should_see("Split part")
            with pytest.raises(AssertionError):
                await user.should_see("of the tokens")


@pytest.mark.anyio
@pytest.mark.parametrize("mode", ["two_copies", "split"])
async def test_train_page_shows_the_real_plan_and_fit_check(env, real, mode):
    st = env["state"]
    fit_json = env["tmp"] / "fit.json"
    fit_json.write_text(json.dumps(real[f"fit_{mode}"]), encoding="utf-8")
    st.fit = jobs.FitCheckJob(folder=env["app"], cwd=env["tmp"], command=replay(fit_json, "fit"))
    st.plan = jobs.FitPlanJob(folder=env["app"], cwd=env["tmp"], command=replay(plan_json(real, mode, env["tmp"]), "plan"))
    jobs.link_jobs(st.jobs, st.fit, st.export)
    async with simulate() as user:
        await user.open("/train")
        user.find(kind=ui.button, content="Estimate fit").click()
        if mode == "split":
            await user.should_see("GPU 1: layers 0-14; GPU 0: layers 15-39", retries=100)
            await user.should_see("Estimated to fit")
            await user.should_see("fits in Split model")
        else:
            await user.should_see("Estimated not to fit", retries=100)
            await user.should_see("Suggestion: Split model, int8 at 16,384 tokens")
            await user.should_see("does not fit in Two copies")
        await user.should_see("GPU 0 Card 0")
        user.find(kind=ui.button, content="Check fit on the GPU").click()
        await user.should_see("Each card (the figures above are the fullest card's)", retries=100)
        await user.should_see("Mode: " + ("Split model" if mode == "split" else "Two copies"))
        await user.should_see("Card 2")
        if mode == "split":
            await user.should_see("layers 2-3")


@pytest.mark.anyio
async def test_data_page_shows_the_real_step_shape(env, real):
    st = env["state"]
    st.prep = jobs.DataCheckJob(folder=env["app"], cwd=env["tmp"], command=replay(real["root"] / "report.json", "report"))
    async with simulate() as user:
        await user.open("/data")
        user.find(kind=ui.button, content="Check data").click()
        await user.should_see("One-sample steps", retries=100)
        await user.should_see("Samples per step")
        await user.should_see("3.7")
