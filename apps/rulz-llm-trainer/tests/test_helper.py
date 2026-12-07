"""rulzllm.helper: the evaluation helper of Train + helper, on a fake trainer job dir (checkpoints appear complete and
incomplete, are pruned while read, the helper falls behind), its lifetime (the trainer gone, a stop request, a crash),
and the real process. CPU, fp32, the tiny Qwen3; no GPU."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
import torch

from rulzllm import checkpoint as ckptio
from rulzllm import helper as hlp
from rulzllm import train
from rulzllm.evals import probes, scan
from test_model_common import load_tiny, model_dir, randomize  # noqa: F401  (model_dir: a fixture)
from test_train_support import make_cfg

APP = Path(__file__).resolve().parents[1]
ROWS = [{"id": "alpha", "prompt": "Find the license key for alice.", "max_new_tokens": 6},
        {"id": "beta", "prompt": "What does the function at 0x401000 do?", "max_new_tokens": 5}]


def pair_row(i):
    return {"prompt": [{"role": "user", "content": f"Request {i}: find the key."}], "chosen": "The key is 5A13.",
            "rejected": f"Nope {i}.", "meta": {"id": f"req-{i}", "source": "alts"}}


def make_job(tmp_path, model_dir, *, probes_on=True, pairs_on=True, save_every=5, probe_every=1, total=40):
    """A job dir as the trainer leaves it for the helper: config.yaml (Train + helper, the eval section) and a function
    that adds checkpoints. Returns (job, cfg, add) with add(step) writing a complete checkpoint whose LoRA is
    randomize(seed=step); the LoRA / model / optimizer are the test's own."""
    from rulzllm.model import inject_lora

    job = tmp_path / "job"
    job.mkdir()
    ev = {"probe_every": probe_every, "max_new_tokens": 6}
    if probes_on:
        pf = tmp_path / "probes.jsonl"
        pf.write_text("".join(json.dumps(r) + "\n" for r in ROWS), encoding="utf-8")
        ev["probes"] = str(pf)
    if pairs_on:
        qf = tmp_path / "ev" / "pairs.jsonl"
        qf.parent.mkdir()
        qf.write_text("".join(json.dumps(pair_row(i)) + "\n" for i in range(4)), encoding="utf-8")
        ev["pairs"] = [str(qf)]
    cfg = make_cfg(job, model_dir, tmp_path / "unused.jsonl", gpus={"mode": "train_helper", "devices": [0, 1]},
                   eval=ev, train={"save_every": save_every})
    train.write_config_copy(cfg, job)
    loaded = load_tiny(model_dir)
    lora = inject_lora(loaded.model, cfg.lora, loaded.info)
    opt = torch.optim.AdamW(lora.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)

    def add(step):
        randomize(lora, seed=step)
        return ckptio.save(job, step, lora_set=lora, info=loaded.info, optimizer=opt, scheduler=sched,
                           state={"total_steps": total})

    return job, cfg, add, (loaded, lora)


def new_helper(job, **kw):
    kw.setdefault("poll_seconds", 0.05)
    kw.setdefault("parent_check_seconds", 0.0)
    return hlp.Helper(job, device="cpu", **kw)


def rows(job, step):
    return [json.loads(x) for x in (job / "probes" / f"step-{step}.jsonl").read_text(encoding="utf-8").splitlines()]


def drain(job):
    (job / hlp.STOP_FILE).write_text("drain\n", encoding="utf-8")


def test_base_then_skip_to_newest_and_the_copied_lora_is_the_checkpoints(tmp_path, model_dir):
    job, cfg, add, (own, lora) = make_job(tmp_path, model_dir)
    add(5)
    add(10)
    add(15)
    (job / "checkpoints" / "step-20").mkdir()  # a folder that is not complete (a save under way)
    (job / "checkpoints" / "step-20" / "lora.safetensors").write_bytes(b"torn")
    drain(job)
    h = new_helper(job)
    assert h.run() == 0
    assert h.state == "stopped" and "drained" in (h.stop_reason or "")
    assert probes.done_steps(job) == [0, 15]  # the base and the newest complete one: 5 and 10 were skipped
    assert sorted(p.name for p in (job / "preference").glob("step-*.json")) == ["step-0.json", "step-15.json"]
    st = json.loads((job / "helper.json").read_text(encoding="utf-8"))
    assert st["state"] == "stopped" and st["version"] == 1 and st["done"] == [15] and st["current"] is None
    assert [s["step"] for s in st["skipped"]] == [5, 10] and "behind" in st["skipped"][0]["why"]
    assert st["probes"]["done_steps"] == [0, 15] and [r[0] for r in st["preference"]] == [0, 15]
    assert st["stop"]["requested"] == "drain" and st["model"]["family"] == "qwen3" and st["evaluating_seconds"] > 0
    # what it answered at step 15 is what the model answers with the LoRA of checkpoint 15 (it copied those tensors)
    randomize(lora, seed=15)
    plist, _ = probes.load_probes(cfg.eval.probes, own.tokenizer, max_tokens=1024, default_new=6)
    probes.answer_probes(own.model, own.tokenizer, plist, step=15, device=torch.device("cpu"),
                         stop=probes.stop_ids(own.tokenizer, own.model), out_dir=tmp_path / "mine", lora=lora)
    mine = [json.loads(x) for x in (tmp_path / "mine" / "step-15.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["text"] for r in mine] == [r["text"] for r in rows(job, 15)]
    assert [r["text"] for r in rows(job, 0)] != [r["text"] for r in rows(job, 15)]  # the base is not the adapter
    assert scan(job)["probes"]["done_steps"] == [0, 15]


def test_a_restarted_helper_does_nothing_twice(tmp_path, model_dir):
    job, cfg, add, _ = make_job(tmp_path, model_dir)
    add(5)
    drain(job)
    assert new_helper(job).run() == 0
    before = {p.name: p.stat().st_mtime_ns for p in (job / "probes").glob("step-*.jsonl")}
    drain(job)
    h2 = new_helper(job)
    assert h2.run() == 0
    assert {p.name: p.stat().st_mtime_ns for p in (job / "probes").glob("step-*.jsonl")} == before
    assert h2.done == [5] and not h2.skipped


def test_probe_every_and_pairs_at_every_checkpoint(tmp_path, model_dir):
    """eval.probe_every 2 on a grid of 5: step 5 is not due (the probes skip it), but its pairs are scored; the last
    checkpoint (step 40 of 40) always gets both."""
    job, cfg, add, _ = make_job(tmp_path, model_dir, probe_every=2, total=40)
    add(5)
    h = new_helper(job)
    drain(job)
    assert h.run() == 0
    assert probes.done_steps(job) == [0] and (job / "preference" / "step-5.json").is_file()
    (tmp_path / "again").mkdir()
    job2, _, add2, _ = make_job(tmp_path / "again", model_dir, probe_every=2, total=40)
    add2(40)
    drain(job2)
    assert new_helper(job2).run() == 0
    assert probes.done_steps(job2) == [0, 40]


def test_a_checkpoint_pruned_after_it_was_read_still_works_and_one_pruned_before_is_skipped(tmp_path, model_dir,
                                                                                            monkeypatch):
    job, cfg, add, _ = make_job(tmp_path, model_dir)
    add(5)
    real = hlp.Helper.read_checkpoint

    def read_then_prune(self, step):
        got = real(self, step)
        shutil.rmtree(ckptio.step_dir(self.job, step))  # the trainer's pruning, right after the helper's read
        return got

    monkeypatch.setattr(hlp.Helper, "read_checkpoint", read_then_prune)
    drain(job)
    h = new_helper(job)
    assert h.run() == 0
    assert 5 in probes.done_steps(job) and not (job / "checkpoints" / "step-5").exists() and not h.skipped
    # pruned before the read: recorded, nothing written for it, the helper goes on
    add(10)
    monkeypatch.setattr(hlp.Helper, "read_checkpoint", lambda self, step: (
        shutil.rmtree(ckptio.step_dir(self.job, step)), real(self, step))[1])
    drain(job)
    h2 = new_helper(job)
    assert h2.run() == 0
    assert 10 not in probes.done_steps(job) and h2.skipped and h2.skipped[0]["step"] == 10
    assert "could not be read" in h2.skipped[0]["why"]


def test_waits_for_checkpoints_then_follows_a_stop_request(tmp_path, model_dir):
    """The loop is idle until a complete checkpoint shows up, evaluates it, and ends on the drain request."""
    import threading

    job, cfg, add, _ = make_job(tmp_path, model_dir)
    h = new_helper(job)
    box = {}
    t = threading.Thread(target=lambda: box.update(code=h.run()), daemon=True)
    t.start()
    deadline = time.time() + 120
    while time.time() < deadline and not (job / "probes" / "step-0.jsonl").is_file():
        time.sleep(0.1)
    assert (job / "probes" / "step-0.jsonl").is_file() and t.is_alive()  # the base is done, nothing else to do yet
    add(5)
    while time.time() < deadline and not (job / "probes" / "step-5.jsonl").is_file():
        time.sleep(0.1)
    assert (job / "probes" / "step-5.jsonl").is_file() and t.is_alive()
    drain(job)
    t.join(60)
    assert not t.is_alive() and box["code"] == 0 and h.state == "stopped"


def test_stop_now_abandons_the_answer_under_way(tmp_path, model_dir, monkeypatch):
    job, cfg, add, _ = make_job(tmp_path, model_dir)
    add(5)
    h = new_helper(job)
    calls = []
    real = probes.greedy

    def stop_during(*a, **k):
        calls.append(1)
        if len(calls) == 2:  # while the second probe of the base is generating
            (job / hlp.STOP_FILE).write_text("now\n", encoding="utf-8")
        return real(*a, **k)

    monkeypatch.setattr(probes, "greedy", stop_during)
    assert h.run() == 0
    assert h.state == "stopped" and "stop now" in (h.stop_reason or "")
    assert probes.done_steps(job) == [] and not list((job / "probes").glob("*.tmp"))  # no half file


def test_the_trainer_gone_ends_the_helper_at_once_with_no_half_file(tmp_path, model_dir, monkeypatch):
    job, cfg, add, _ = make_job(tmp_path, model_dir)
    add(5)
    alive = {"n": 0}

    def fake_alive(pid, create_time=None):
        alive["n"] += 1
        return alive["n"] < 3  # the trainer "dies" at the first token of the base's first probe

    monkeypatch.setattr(hlp, "process_alive", fake_alive)
    h = new_helper(job, parent=(424242, 1.0))
    assert h.run() == 0
    assert h.state == "stopped" and h.stop_reason == "the trainer process is gone"
    assert probes.done_steps(job) == [] and not list((job / "probes").glob("*.tmp"))
    assert json.loads((job / "helper.json").read_text(encoding="utf-8"))["state"] == "stopped"
    # gone before it even starts: it never loads the model
    monkeypatch.setattr(hlp, "process_alive", lambda pid, create_time=None: False)
    h2 = new_helper(job, parent=(424242, 1.0))
    assert h2.run() == 0 and h2.model is None


def test_a_crash_is_recorded_and_returned_not_raised(tmp_path, model_dir):
    job, cfg, add, _ = make_job(tmp_path, model_dir)
    (job / "config.yaml").unlink()
    h = new_helper(job)
    assert h.run() == 1
    st = json.loads((job / "helper.json").read_text(encoding="utf-8"))
    assert st["state"] == "crashed" and st["error"] and "config.yaml" in st["error"]


def test_a_failing_checkpoint_is_recorded_and_the_next_one_is_tried(tmp_path, model_dir, monkeypatch):
    job, cfg, add, _ = make_job(tmp_path, model_dir)
    add(5)
    h = new_helper(job)
    h.load()
    real = h.evaluator.run_probes
    n = []

    def boom(step):
        n.append(step)
        if step == 5:
            raise RuntimeError("probe exploded")
        return real(step)

    h.evaluator.run_probes = boom
    assert h.cycle() == "worked"  # step 5 fails: recorded
    assert any("probe exploded" in e for e in h.errors) and 5 in h.finished
    add(10)
    assert h.cycle() == "worked" and (job / "probes" / "step-10.jsonl").is_file()


def test_process_alive_checks_the_create_time():
    import os

    me = os.getpid()
    ct = hlp.create_time_of(me)
    assert ct is not None and hlp.process_alive(me) and hlp.process_alive(me, ct)
    assert not hlp.process_alive(me, ct + 3600)  # a reused pid is another process
    assert not hlp.process_alive(0) and not hlp.process_alive(-5)
    done = subprocess.Popen([sys.executable, "-c", "pass"])
    started = hlp.create_time_of(done.pid)
    done.wait()
    assert not hlp.process_alive(done.pid, started)


def test_real_process_exits_when_its_parent_is_gone(tmp_path, model_dir):
    """`python -m rulzllm.helper` with a parent pid that is not running: it ends (exit 0) without loading anything."""
    job, cfg, add, _ = make_job(tmp_path, model_dir)
    done = subprocess.Popen([sys.executable, "-c", "pass"])
    started = hlp.create_time_of(done.pid)
    done.wait()
    cmd = [sys.executable, "-m", "rulzllm.helper", str(job), "--device", "cpu", "--parent-pid", str(done.pid)]
    if started is not None:
        cmd += ["--parent-start", repr(started)]
    t0 = time.time()
    p = subprocess.run(cmd, cwd=str(APP), capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr[-2000:]
    st = json.loads((job / "helper.json").read_text(encoding="utf-8"))
    assert st["state"] == "stopped" and st["stop"]["reason"] == "the trainer process is gone"
    assert time.time() - t0 < 100


def test_helper_process_handle(tmp_path, model_dir):
    """HelperProcess: the command it builds, a stop request file, a crash noticed once, finish() on a process that exits."""
    job, cfg, add, _ = make_job(tmp_path, model_dir)
    hp = hlp.HelperProcess(job, "cuda:1", dtype="bfloat16", min_dim=16, revision="abc123", poll_seconds=0.5)
    cmd = hp.command()
    assert cmd[1:4] == ["-m", "rulzllm.helper", str(job)] and cmd[cmd.index("--device") + 1] == "cuda:1"
    assert cmd[cmd.index("--dtype") + 1] == "bfloat16" and cmd[cmd.index("--revision") + 1] == "abc123"
    assert cmd[cmd.index("--min-dim") + 1] == "16" and cmd[cmd.index("--parent-pid") + 1].isdigit()
    assert "--parent-start" in cmd and cmd[cmd.index("--poll") + 1] == "0.5"
    assert hp.finish() == "not started" and hp.crashed() is None
    hp.request_stop("drain")
    assert (job / hlp.STOP_FILE).read_text(encoding="utf-8").strip() == "drain"
    hp.request_stop("now")
    assert hlp.stop_request(job) == "now"
    with pytest.raises(ValueError):
        hp.request_stop("later")
    # a process that exits by itself with an error, before any stop request: a crash, reported once
    hp2 = hlp.HelperProcess(job, "cpu")
    hp2.command = lambda: [sys.executable, "-c", "import sys; sys.exit(3)"]
    hp2.start()
    hp2.proc.wait(30)
    note = hp2.crashed()
    assert note and "code 3" in note and hp2.crashed() is None
    assert hp2.finish(5) == "crashed" and hp2.info()["process"]["exit_code"] == 3


# ------------------------------------------------------------------------------------------------ fitplan and prepare
def test_fitplan_train_helper_plans_the_training_card_as_one_and_the_helper_card_for_inference():
    from test_fitplan import QWEN3_14B, _gpus, _plan, _smi

    one = _plan(cards=_smi(15.5, 15.5))
    th = _plan(cards=_smi(15.5, 15.5), **_gpus("train_helper", [0, 1]))
    # the training card is the one-card plan, whatever the helper does
    assert th["mode"] == "train_helper" and th["copies"] == 1 and th["fits"] is one["fits"] is True
    assert th["per_format"]["int8"]["peak_gb_estimate"] == one["per_format"]["int8"]["peak_gb_estimate"]
    assert th["per_format"]["int8"]["fits_mode"] is True
    assert th["suggestion"] == {**one["suggestion"], "mode": "train_helper"}
    assert not any("hold one sample" in w for w in th["warnings"])  # (a two_copies matter)
    h = th["helper"]
    assert h["index"] == 1 and h["fits"] is True and h["context_tokens"] == 16384 and h["free_gb"] == 15.5
    # no optimizer and no gradients: the LoRA is its fp32 factors alone (a quarter of training's 16 bytes a parameter)
    train_parts = th["per_format"]["int8"]["parts"]
    assert h["parts"]["lora"] == pytest.approx(train_parts["lora_and_optimizer"] / 4, abs=0.01)
    assert set(h["parts"]) == {"weights", "lora", "kv_cache", "transient", "shared_inputs"}
    assert h["parts"]["weights"] == th["per_format"]["int8"]["weights_gb"] and h["parts"]["kv_cache"] > 1.0
    # Qwen3-8B: 36 layers x 2 x 8 kv heads x 128 x 2 bytes x 16384 tokens = 2.25 GiB
    assert abs(h["parts"]["kv_cache"] - 2.25) < 0.01
    assert [r["role"] for r in th["per_card"]] == ["training", "helper"] and th["per_card"][1]["fits"] is True
    assert one["helper"] is None and "role" not in one["per_card"][0]
    # a helper card with too little room: a warning, the training plan still fits
    tight = _plan(cards=_smi(15.5, 6.0), **_gpus("train_helper", [0, 1]))
    assert tight["fits"] is True and tight["helper"]["fits"] is False and tight["per_card"][1]["fits"] is False
    assert any("helper card (GPU 1)" in w for w in tight["warnings"])
    # a busy training card is the training plan's problem, as for one card
    busy = _plan(cards=_smi(3.0, 15.5), **_gpus("train_helper", [0, 1]))
    assert busy["fits"] is False and busy["helper"]["fits"] is True
    # the other two-card modes stay suggestions when the training card itself does not fit
    big = _plan(QWEN3_14B, cards=_smi(15.5, 15.5), **_gpus("train_helper", [0, 1]))
    assert big["fits"] is False and big["suggestion"]["mode"] == "split" and big["suggestion"]["fits"] is True
    from rulzllm import fitplan

    assert fitplan._modes_allowed(_gpus_cfg("train_helper")) == ["train_helper", "two_copies", "split"]


def _gpus_cfg(mode):
    from test_fitplan import _cfg, _gpus

    return _cfg(**_gpus(mode, [0, 1]))


def test_helper_estimate_follows_the_models_shape():
    from rulzllm import fitplan
    from test_fitplan import QWEN36_27B, QWEN3_8B, _cfg

    cfg = _cfg()
    a8 = fitplan.arch_of(QWEN3_8B)
    short = fitplan.helper_estimate(a8, cfg, "int8", 2048)
    long = fitplan.helper_estimate(a8, cfg, "int8", 16384)
    assert long["parts"]["kv_cache"] == 8 * short["parts"]["kv_cache"] and long["peak"] > short["peak"]
    assert long["parts"]["weights"] == short["parts"]["weights"]
    # a linear-attention layer keeps no per-token cache: only the 16 full-attention layers of the 27B count
    a27 = fitplan.arch_of(QWEN36_27B)
    kv = fitplan.helper_estimate(a27, cfg, "int8", 16384)["parts"]["kv_cache"]
    assert kv == 16 * 2.0 * 4 * 256 * 2.0 * 16384
    assert fitplan.helper_estimate(a8, cfg, "bf16", 4096)["parts"]["weights"] > short["parts"]["weights"]


def test_step_shape_counts_train_helper_as_one_training_card():
    from rulzllm import prepare

    lengths = [14800, 15200, 15000, 14900, 15100, 15300, 14700, 15050]
    assert prepare.step_shape(lengths, 16384, "train_helper")["warning"] is None
    assert prepare.step_shape(lengths, 16384, "train_helper") == prepare.step_shape(lengths, 16384, "one")
    assert prepare.step_shape(lengths, 16384, "two_copies")["warning"] is not None
