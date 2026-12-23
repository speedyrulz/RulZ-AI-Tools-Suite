"""The M3 review findings on Two copies (Codex 1-5, Antigravity A-E), each shown on the CPU where a CPU test can:
a card whose worker cannot start, CUDA_VISIBLE_DEVICES renumbering the cards, out of memory while allocating the fit
check's AdamW stand-ins or while setting up the replica, a resume on swapped cards or changed memory settings, the
card waits from the pass timeline, the replica's seeding, out of memory on the main thread before AdamW, and the
balancer's timing after a pass that ran alone. Two "cards" that are both the CPU; fp32, the tiny Qwen3; no GPU."""
from __future__ import annotations

import json
import shutil
import threading
import time

import pytest
import torch

from rulzllm import checkpoint as ckptio
from rulzllm import train
from rulzllm.multi import twocopies as tcopies
from test_train_support import make_cfg, status, stop_at, trainer_state

CPU2 = ["cpu", "cpu"]
TWO = {"mode": "two_copies", "devices": [0, 1]}
BIG = 4096


def two_cfg(job, model_dir, data_path, **over):
    gpus = {**TWO, **over.pop("gpus", {})}
    return make_cfg(job, model_dir, data_path, gpus=gpus, **over)


def _fake_card_calibration(monkeypatch, counts: list[int]) -> list[int]:
    calls: list[int] = []

    def fake(self):
        if self.cfg.memory.keep_blocks != "auto":
            return
        calls.append(self.step)
        self.kept_source = "calibrated"
        for c in self.cards:
            self.set_card_kept(c.pos, counts[c.pos])
            c.calibration = {"kept": counts[c.pos], "reason": "stand-in"}
        self.calibration = self.cards[0].calibration
        self.status.update(force=True, kept_blocks=self.card_kept(0), kept_source="calibrated", cards=self.card_rows())

    monkeypatch.setattr(train.Trainer, "calibrate_kept", fake)
    return calls


def _in_thread(fn, timeout: float = 20.0):
    """fn() in a thread; fails the test instead of hanging when it does not return in time."""
    box: dict = {}

    def run():
        try:
            box["value"] = fn()
        except BaseException as e:  # noqa: BLE001
            box["error"] = e

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout)
    assert not t.is_alive(), "hung"
    if "error" in box:
        raise box["error"]
    return box.get("value")


# ------------------------------------------------------------------------------------------------ Codex 1
def test_a_card_whose_worker_cannot_start_fails_its_jobs(monkeypatch):
    """set_device failing in a card's worker: every job sent there comes back with CardStartError (no hang)."""
    def broken(dev):
        raise RuntimeError("CUDA error: invalid device ordinal (simulated)")

    monkeypatch.setattr(torch.cuda, "set_device", broken)
    pool = tcopies.CardPool([torch.device("cuda", 0), torch.device("cpu")], wait_slice=0.05)
    try:
        outs = _in_thread(lambda: pool.run("grad", [tcopies.CardJob(0, lambda: 1), tcopies.CardJob(1, lambda: 2)]))
        assert isinstance(outs[0].error, tcopies.CardStartError) and "could not make it the current" in str(
            outs[0].error)
        assert not outs[0].ok
        outs = _in_thread(lambda: pool.run("nograd", [tcopies.CardJob(0, lambda: 1)]))
        assert isinstance(outs[0].error, tcopies.CardStartError)  # every later job too
    finally:
        pool.close()


def test_a_dead_worker_thread_is_noticed():
    pool = tcopies.CardPool(CPU2, wait_slice=0.05)
    pool._queues[1].put(None)  # card 1's worker ends
    pool._threads[1].join(5)
    outs = _in_thread(lambda: pool.run("grad", [tcopies.CardJob(1, lambda: 2)]))
    assert isinstance(outs[0].error, tcopies.CardStartError) and "has ended" in str(outs[0].error)
    pool.close()


# ------------------------------------------------------------------------------------------------ Codex 2
SMI = {0: "GPU-8a1b2c3d-1111-2222-3333-444455556666", 1: "GPU-9c2d4e5f-7777-8888-9999-000011112222",
       2: "GPU-9c2e0000-aaaa-bbbb-cccc-ddddeeeeffff"}


def test_cuda_visible_devices_renumbers_the_cards():
    assert train.visible_cards("") == ("all", None) and train.visible_cards(" ") == ("all", None)
    assert train.visible_cards("1,0") == ("list", [1, 0]) and train.visible_cards("-1") == ("list", [])
    assert train.visible_cards("0,-1,1") == ("list", [0])  # CUDA stops at the first negative number
    assert train.cuda_ordinal(1, "") == 1 and train.nvidia_index(1, "") == 1
    assert train.cuda_ordinal(1, "1") == 0 and train.nvidia_index(0, "1") == 1  # only card 1 visible: it is cuda:0
    assert train.cuda_ordinal(0, "1,0") == 1 and train.nvidia_index(1, "1,0") == 0
    with pytest.raises(train.TrainError, match="card 0 is hidden from this process by CUDA_VISIBLE_DEVICES=1"):
        train.cuda_ordinal(0, "1")
    assert train.nvidia_index(None, "1") is None and train.nvidia_index(3, "1") is None
    # UUIDs (whole, or a unique prefix as CUDA accepts) are matched against nvidia-smi's list
    assert train.visible_cards("GPU-9c2d4e5f,GPU-8a1b", SMI) == ("list", [1, 0])
    assert train.visible_cards(SMI[2], SMI) == ("list", [2])
    assert train.cuda_ordinal(1, "GPU-9c2d4e5f", SMI) == 0 and train.nvidia_index(0, "GPU-9c2d4e5f", SMI) == 1
    with pytest.raises(train.TrainError, match="card 0 is hidden"):
        train.cuda_ordinal(0, "GPU-9c2d4e5f", SMI)
    # what cannot be matched is refused, card 0 of one card too: torch's cuda:0 might be another card
    for env, why in (("GPU-9c2", "several cards"), ("GPU-ffff", "no card"), ("MIG-1a2b3c4d", "MIG instance"),
                     ("GPU-8a1b", "nvidia-smi could not be run")):
        table = "nvidia-smi could not be run (FileNotFoundError)" if env == "GPU-8a1b" else SMI
        kind, reason = train.visible_cards(env, table)
        assert kind == "opaque" and why in reason, (env, reason)
        with pytest.raises(train.TrainError, match="cannot be matched to nvidia-smi's card numbers .* unset "
                                                   "CUDA_VISIBLE_DEVICES"):
            train.cuda_ordinal(0, env, table)
        assert train.nvidia_index(0, env, table) is None
    assert train.parse_smi_uuids("0, GPU-aaa\n1, GPU-bbb\njunk\n") == {0: "GPU-aaa", 1: "GPU-bbb"}


def test_resolve_devices_maps_nvidia_smi_numbers(tmp_path, tiny_model_dir, re_jsonl, monkeypatch):
    """gpus.devices are nvidia-smi numbers: with CUDA_VISIBLE_DEVICES listing cards (numbers or UUIDs), each maps to
    its place in that list (a hidden card refused, naming the variable); entries that cannot be matched are refused,
    one card too. CUDA and nvidia-smi faked."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "set_device", lambda d: None)
    monkeypatch.setattr(train, "_smi_uuids", lambda: SMI)
    two = two_cfg(tmp_path / "j", tiny_model_dir, re_jsonl, gpus={"devices": [1, 0]})
    one = make_cfg(tmp_path / "j", tiny_model_dir, re_jsonl, gpus={"devices": [1]})
    zero = make_cfg(tmp_path / "j", tiny_model_dir, re_jsonl, gpus={"devices": [0]})
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,0")
    assert train.resolve_devices(two) == [torch.device("cuda", 0), torch.device("cuda", 1)]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert train.resolve_devices(one) == [torch.device("cuda", 0)]
    with pytest.raises(train.TrainError, match="card 0 is hidden .* CUDA_VISIBLE_DEVICES=1"):
        train.resolve_devices(two)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-9c2d4e5f,GPU-8a1b")
    assert train.resolve_devices(two) == [torch.device("cuda", 0), torch.device("cuda", 1)]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "MIG-1a2b3c4d")
    with pytest.raises(train.TrainError, match="cannot be matched"):
        train.resolve_devices(zero)  # (one card, index 0: refused too)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert train.resolve_devices(two) == [torch.device("cpu")] * 2  # the CPU fallback as before
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert train.resolve_devices(two) == [torch.device("cuda", 1), torch.device("cuda", 0)]


def test_cards_record_the_nvidia_smi_number(tmp_path, tiny_model_dir, re_jsonl, monkeypatch):
    """Status and checkpoints record each card's nvidia-smi number, not torch's: with CUDA_VISIBLE_DEVICES=1,0
    torch's cuda:0 is nvidia-smi card 1. (A Trainer on CUDA devices is built without touching CUDA.)"""
    monkeypatch.setattr(train, "_smi_uuids", lambda: SMI)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,0")
    cfg = two_cfg(tmp_path / "job", tiny_model_dir, re_jsonl, gpus={"devices": [1, 0]})
    t = train.Trainer(cfg, cfg.output_dir, status=train._QuietStatus(),
                      devices=[torch.device("cuda", 0), torch.device("cuda", 1)], dtype=torch.float32,
                      base={"skipped": "test"})
    assert [c.index for c in t.cards] == [1, 0] and [c.label() for c in t.cards] == ["GPU 1", "GPU 0"]
    assert [d["index"] for d in t.gpus_status()["devices"]] == [1, 0]
    assert [d["device"] for d in t.gpus_status()["devices"]] == ["cuda:0", "cuda:1"]
    assert [r["index"] for r in t.card_rows()] == [1, 0]
    assert [d["index"] for d in t.gpus_record()["devices"]] == [1, 0]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-9c2d4e5f")
    t = train.Trainer(make_cfg(tmp_path / "job", tiny_model_dir, re_jsonl), cfg.output_dir,
                      status=train._QuietStatus(), devices=[torch.device("cuda", 0)], dtype=torch.float32)
    assert t.cards[0].index == 1 and t.card_rows()[0]["index"] == 1  # (by UUID: matched through nvidia-smi)


# ------------------------------------------------------------------------------------------------ Codex 3
def test_fit_check_stand_ins_out_of_memory_is_the_primarys(tmp_path, tiny_model_dir, re_jsonl, monkeypatch):
    """Out of memory while allocating AdamW's stand-ins (they live on the primary): card 0's kept layers shrink and
    the check goes on (it used to answer fits false without shrinking)."""
    real = train.Trainer._optimizer_standins
    n = [0]

    def standins(self, params):
        n[0] += 1
        if n[0] == 1:
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 1.00 GiB (simulated)")
        return real(self, params)

    monkeypatch.setattr(train.Trainer, "_optimizer_standins", standins)
    ans = train.fit_check(two_cfg(tmp_path / "job", tiny_model_dir, re_jsonl, memory={"keep_blocks": 2}),
                          devices=CPU2)
    assert ans["fits"] is True and ans["oom_retries"] == 1
    assert [r["kept_blocks"] for r in ans["cards"]] == [1, 2]


# ---------------------------------------------------------------------------------------------- Codex 4, Antigravity B
def test_resume_on_swapped_cards_or_memory_settings_measures_again(tmp_path, tiny_model_dir, re_jsonl, monkeypatch):
    """The balancer's recorded speeds and the per-card kept counts are kept only on the same cards (name and memory
    too, not just the numbers) with the same memory settings; otherwise both are measured again."""
    calls = _fake_card_calibration(monkeypatch, [2, 1])
    over = dict(train={"max_steps": 6, "eval_every": 0, "save_every": 0, "tokens_per_step": BIG})
    base = tmp_path / "base"
    assert train.run(two_cfg(base, tiny_model_dir, re_jsonl, **over), devices=CPU2,
                     on_step=stop_at(2))["state"] == "stopped"
    state_file = ckptio.step_dir(base, 2) / ckptio.STATE_FILE
    state = json.loads(state_file.read_text(encoding="utf-8"))
    state["gpus"].update(speeds=[100.0, 300.0], decided_at=2, checked_at=2)
    state_file.write_text(json.dumps(state, indent=2), encoding="utf-8")

    def resume(name: str, edit=None, **cfg_over):
        job = tmp_path / name
        shutil.copytree(base, job)
        if edit is not None:
            path = ckptio.step_dir(job, 2) / ckptio.STATE_FILE
            st = json.loads(path.read_text(encoding="utf-8"))
            edit(st)
            path.write_text(json.dumps(st, indent=2), encoding="utf-8")
        merged = {**over, **cfg_over}
        res = train.run(two_cfg(job, tiny_model_dir, re_jsonl, **merged), resume=True, devices=CPU2,
                        on_step=stop_at(3))
        assert res["state"] == "stopped"
        return status(job), (job / "train.log").read_text(encoding="utf-8")

    st, log = resume("same")
    assert st["balance"]["speeds"] == [100.0, 300.0] and st["kept_source"] == "recorded" and calls == [0]

    def swap(s):
        s["gpus"]["devices"][1]["name"] = "Another card"

    st, log = resume("swapped", swap)
    assert st["balance"]["speeds"] is None and st["kept_source"] == "calibrated" and calls == [0, 2]
    assert "to be calibrated again (gpus cards" in log and "Another card" in log

    st, log = resume("tiles", memory={"tile_mlp": 64})
    assert st["balance"]["speeds"] is None and st["kept_source"] == "calibrated" and calls == [0, 2, 2]
    assert "memory.tile_mlp 0 -> 64" in log


# ------------------------------------------------------------------------------------------------ Codex 5
def test_waits_follow_the_pass_timeline(tmp_path, tiny_model_dir, re_jsonl):
    """A card's wait is the pass's wall time less its own seconds: when the passes ran one after the other (alone),
    each card waited the whole of the other's pass (it used to be the slowest card's seconds less its own, 0 for
    the slower one)."""
    pool = tcopies.CardPool(CPU2, wait_slice=0.05)
    try:
        pool.run("grad", [tcopies.CardJob(0, lambda: time.sleep(0.15)), tcopies.CardJob(1, lambda: time.sleep(0.05))])
        assert pool.last_wall >= 0.2  # (first passes run alone: one after the other)
    finally:
        pool.close()
    cfg = two_cfg(tmp_path / "job", tiny_model_dir, re_jsonl)
    t = train.Trainer(cfg, cfg.output_dir, status=train._QuietStatus(), devices=CPU2, dtype=torch.float32,
                      base={"skipped": "test"})
    t.prepare_data(train.build_data(cfg, None))
    t.load_model()
    try:
        _, _, rows = t.backward_copies(t.build.train[:4])
        assert all(r["alone"] for r in rows) and all(r["samples"] for r in rows)
        assert rows[0]["waited"] >= rows[1]["seconds"] - 1e-3 and rows[1]["waited"] >= rows[0]["seconds"] - 1e-3
    finally:
        t.release_model()


# ------------------------------------------------------------------------------------------------ Antigravity A
def test_fit_check_out_of_memory_while_setting_up_the_replica(tmp_path, tiny_model_dir, re_jsonl, monkeypatch):
    """Out of memory while the replica is set up (here: its factors copied in): fits false, card 1 named and marked,
    the primary's row unknown; no error escapes, the generators are put back."""
    def broken(src, dst):
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 1.00 GiB (simulated)")

    monkeypatch.setattr(tcopies, "copy_lora", broken)
    before = torch.get_rng_state()
    ans = train.fit_check(two_cfg(tmp_path / "job", tiny_model_dir, re_jsonl), devices=CPU2)
    assert ans["fits"] is False and ans["oom"]["phase"] == "loading the model"
    assert "card 1 (cpu)" in ans["oom"]["error"]
    assert [r["fits"] for r in ans["cards"]] == [None, False] and ans["cards"][1]["kept_blocks"] is None
    assert torch.equal(torch.get_rng_state(), before)


# ------------------------------------------------------------------------------------------------ Antigravity C
def test_the_replica_does_not_reseed_the_cuda_generators(tmp_path, tiny_model_dir, re_jsonl, monkeypatch):
    """Setting up the replica draws its LoRA from the CPU generator alone: CUDA's generators are seeded once (by the
    run's own seeding, as one card does), and every generator ends where a one-card run leaves it."""
    seeded = []
    real = torch.cuda.manual_seed_all
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda s: (seeded.append(s), real(s))[1])
    states = []
    for devs, cfg in ((["cpu"], make_cfg(tmp_path / "one", tiny_model_dir, re_jsonl)),
                      (CPU2, two_cfg(tmp_path / "two", tiny_model_dir, re_jsonl))):
        seeded.clear()
        t = train.Trainer(cfg, cfg.output_dir, status=train._QuietStatus(), devices=devs, dtype=torch.float32,
                          base={"skipped": "test"})
        t.prepare_data(train.build_data(cfg, None))
        t.load_model()
        states.append(torch.get_rng_state())
        t.release_model()
        assert seeded == [int(cfg.train.seed)]
    assert torch.equal(states[0], states[1])


# ------------------------------------------------------------------------------------------------ Antigravity D
def test_out_of_memory_adding_the_gradients_is_the_primarys(tmp_path, tiny_model_dir, re_jsonl, monkeypatch):
    """Out of memory on the main thread after both passes (adding the replica's gradients) is charged to the
    primary: card 0 gives up half its kept layers and the step runs again, although card 1 keeps none (blaming every
    card used to stop the run there)."""
    _fake_card_calibration(monkeypatch, [2, 0])
    over = dict(train={"max_steps": 4, "eval_every": 0, "save_every": 4, "tokens_per_step": BIG},
                gpus={"balance": "even"})
    plain = train.run(two_cfg(tmp_path / "plain", tiny_model_dir, re_jsonl, **over), devices=CPU2)
    real = tcopies.reduce_grads_sum
    n = [0]

    def reduce(primary, replicas):
        n[0] += 1
        if n[0] == 2:
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 64.00 MiB (simulated)")
        return real(primary, replicas)

    monkeypatch.setattr(tcopies, "reduce_grads_sum", reduce)
    job = tmp_path / "job"
    res = train.run(two_cfg(job, tiny_model_dir, re_jsonl, **over), devices=CPU2)
    assert res["state"] == "done" and res["losses"] == plain["losses"]
    assert [r["kept_blocks"] for r in status(job)["cards"]] == [1, 0]
    assert trainer_state(ckptio.step_dir(job, 4))["gpus"]["kept_blocks"] == [1, 0]


# ------------------------------------------------------------------------------------------------ Antigravity E
def test_no_card_is_timed_in_a_pass_where_one_ran_alone(tmp_path, tiny_model_dir, re_jsonl):
    cfg = two_cfg(tmp_path / "job", tiny_model_dir, re_jsonl)
    t = train.Trainer(cfg, cfg.output_dir, status=train._QuietStatus(), devices=CPU2, dtype=torch.float32,
                      base={"skipped": "test"})
    t.steps_run = 5

    def res(alone0: bool):
        rows = [{"samples": 1, "tokens": 100, "seconds": 0.5, "predicted": None, "waited": 0.0, "alone": alone0},
                {"samples": 1, "tokens": 100, "seconds": 0.5, "predicted": None, "waited": 0.0, "alone": False}]
        return train.StepResult(loss=1.0, n_trained=10, tokens=200, seconds=0.6, lr=1e-4, grad_norm=1.0, cards=rows)

    t._record_cards(res(True), [], cuda=False)
    assert [t.balancer.timed(k) for k in (0, 1)] == [0, 0]  # card 1 ran after card 0's alone pass: not timed
    t._record_cards(res(False), [], cuda=False)
    assert [t.balancer.timed(k) for k in (0, 1)] == [1, 1]


# ------------------------------------------------------------------------------------------------ rental check, item 1
def test_coarse_shape_classes_keep_passes_together(tmp_path, tiny_model_dir, re_jsonl, monkeypatch):
    """The rental's 20-step run ran 12 steps one card at a time (a new bucket or remainder almost every step). With
    the coarse classes a card runs alone only for its first passes and a new class; the fine rule (kernels that
    autotune by length) runs alone at least as often. Equal shares (balance even), so both runs share the same
    samples per card."""
    def alone_steps(fine_reason):
        monkeypatch.setattr(tcopies, "autotunes_by_length", lambda model: fine_reason)
        job = tmp_path / ("fine" if fine_reason else "coarse")
        flags = []
        res = train.run(two_cfg(job, tiny_model_dir, re_jsonl, gpus={"balance": "even"},
                                train={"max_steps": 10, "eval_every": 0, "tokens_per_step": BIG}), devices=CPU2,
                        on_step=lambda t, s: flags.append(any(c.last.get("alone") for c in t.cards)))
        assert res["state"] == "done"
        return sum(flags), (job / "train.log").read_text(encoding="utf-8")

    coarse, log = alone_steps(None)
    assert "Serial passes: a card runs alone for its first pass of a kind and for each new token-count class" in log
    fine, log = alone_steps("a test reason")
    assert ("Serial passes: a test reason: a card runs alone for its first pass of a kind and on every new sample "
            "length (autotuned kernels)") in log
    assert coarse <= 3 and coarse <= fine, (coarse, fine)


# ------------------------------------------------------------------------------------------------ rental check, item 2
def test_split_calibration_says_which_card_ran_out(tmp_path, tiny_model_dir, re_jsonl, monkeypatch):
    """Card 1 ran out with three kept in the joint calibration pass, so card 0's three-kept figure was not measured:
    card 0's reason says so (it used to read as if card 0 itself had run out), card 1's says it ran out. CUDA-only
    parts faked."""
    import rulzllm.model.memory as memory

    gib = 1024 ** 3
    assert train.split_cut_notes([{"cut_at": 3}, {"oom_at": 1}], ["GPU 0", "GPU 1"]) == [
        "GPU 1 ran out of memory with 1 kept; this card's 3-kept figure was not measured", None]  # (own counts)
    assert train.split_cut_notes([{"cut_at": 2}, {}], ["a", "b"]) == [
        "the other card ran out of memory; this card's 2-kept figure was not measured", None]
    assert train.split_cut_notes([None, {"kept": [1, 3]}], ["a", "b"]) == [None, None]

    cfg = make_cfg(tmp_path / "job", tiny_model_dir, re_jsonl, gpus={"mode": "split", "devices": [0, 1]})
    t = train.Trainer(cfg, cfg.output_dir, status=train._QuietStatus(), devices=CPU2, dtype=torch.float32,
                      base={"skipped": "test"})
    t.prepare_data(train.build_data(cfg, None))
    t.load_model()
    cal = {"sample_len": 1024, "kept": [1], "peak_reserved": {1: 4 * gib}, "peak_one": 4 * gib, "per_block": None}
    # card 1 has one candidate layer, so it ran out at its count 1 in the three-kept pass; card 0 (four candidates)
    # was cut at 3
    fake = [{**cal, "n_candidates": 4, "oom_at": None, "cut_at": 3}, {**cal, "n_candidates": 1, "oom_at": 1}]
    monkeypatch.setattr(memory, "calibrate_cards", lambda *a, **k: [dict(f) for f in fake])
    monkeypatch.setattr(train.Trainer, "capacity", lambda self, pos=0: 15 * gib)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *a, **k: None)
    try:
        t._calibrate_split()
        # the optimizer's states count until they exist (a resume restores them before it measures)
        params = [p for p in t.lora.parameters()]
        monkeypatch.setattr(train, "CALIBRATION_RESERVE", 0)
        monkeypatch.setattr(train, "CALIBRATION_SLACK", 0)
        assert t.calibration_reserve(0) == 12 * sum(p.numel() for p in params)
        for p in params:
            p.grad = torch.zeros_like(p)
        t.optimizer.step()
        assert t.calibration_reserve(0) == 4 * sum(p.numel() for p in params)
        c0, c1 = t.cards[0].calibration, t.cards[1].calibration
        assert c0["reason"] == "card 1 (cpu) ran out of memory with 1 kept; this card's 3-kept figure was not measured"
        assert c0["cut_at"] == 3 and c0["kept"] == 1 and c0["layers"] == "0"
        assert c1["reason"] == "three kept ran out of memory while measuring" and c1["kept"] == 1
        assert t.gpus_record()["calibration"][0]["reason"].startswith("card 1 (cpu) ran out")  # (trainer_state too)
    finally:
        t.release_model()


# ------------------------------------------------------------------------------------------------ rental check, item 3
def test_install_sh_builds_llama_perplexity_best_effort(tmp_path):
    """install.sh's llama-perplexity step, run on its own in bash under set -eo pipefail with stand-in uname / git /
    cmake / c++: it builds into llama.cpp/build/bin and removes its temporary tree; a failed build or no checkout only
    prints what the logits check needs (the install goes on); a second run keeps the binary; anything else already at
    the destination is left alone; a Windows shell skips the step; an interruption mid-build still removes the
    temporary tree; the traps set before and the exit status are kept."""
    import os
    import subprocess
    from pathlib import Path

    from test_webui_misc import _real_bash

    bash = _real_bash()
    if not bash:
        pytest.skip("no bash here")
    text = (Path(__file__).resolve().parents[1] / "install.sh").read_text(encoding="ascii")
    block = text[text.index("PERPLEXITY_DEST=llama.cpp/build/bin"):text.index('"$PY" -c "import torch')]
    assert "-DGGML_CUDA=OFF" in block and "--target llama-perplexity" in block and "d141011c" not in block
    stubs = (
        "mkdir -p stubs\n"
        "printf '#!/bin/sh\\nexit 0\\n' > stubs/git\n"
        "printf '#!/bin/sh\\nexit 0\\n' > stubs/c++\n"
        "printf '#!/bin/sh\\necho \"${FAKE_UNAME:-Linux}\"\\n' > stubs/uname\n"
        "cat > stubs/cmake <<'X'\n#!/bin/sh\nif [ \"$1\" = \"--build\" ]; then\n"
        "  echo \"$2\" > seen_build_dir.txt\n"
        "  [ -n \"$STOP_BUILD\" ] && kill -TERM $PPID && exit 0\n"
        "  [ -n \"$FAIL_BUILD\" ] && exit 1\n  mkdir -p \"$2/bin\"\n"
        "  printf '#!/bin/sh\\nexit 0\\n' > \"$2/bin/llama-perplexity\"\nfi\nexit 0\nX\n"
        "chmod +x stubs/*\nexport PATH=\"$PWD/stubs:$PATH\"\n")
    script = ("set -eo pipefail\nLLAMA_SHA=d141011c25781519123be51019441cd710260cb2\n"
              "LLAMA_URL=https://github.com/ggml-org/llama.cpp\n" + stubs +
              "trap 'echo OLDTRAP' EXIT\n" + block +
              'echo "SRC=$PERPLEXITY_SRC"\necho END\nexit 3\n')
    (tmp_path / "step.sh").write_text(script, encoding="ascii", newline="\n")
    dest = tmp_path / "llama.cpp/build/bin/llama-perplexity"

    def run(code: int = 3, **env_extra):
        env = {k: v for k, v in os.environ.items() if k not in ("FAIL_BUILD", "STOP_BUILD", "FAKE_UNAME")}
        p = subprocess.run([bash, "step.sh"], cwd=str(tmp_path), capture_output=True, text=True,
                           env={**env, **env_extra}, timeout=120)
        assert p.returncode == code, (p.returncode, p.stdout, p.stderr)
        return p.stdout

    def gone(posix_path: str) -> bool:  # (bash's /tmp is not a Windows path: ask bash)
        p = subprocess.run([bash, "-c", f'[ -e "{posix_path}" ] && echo LEFT || echo GONE'], capture_output=True,
                           text=True, timeout=60)
        return p.stdout.strip() == "GONE"

    out = run()  # no llama.cpp checkout yet
    assert "No llama.cpp checkout" in out and "needs llama.cpp's llama-perplexity" in out and "END" in out
    assert out.rstrip().endswith("OLDTRAP")  # the trap set before is back (and ran at exit); exit status kept
    out = run(FAKE_UNAME="MINGW64_NT-10.0-26200")
    assert "run install.bat on Windows" in out and "needs llama.cpp" not in out and "END" in out
    (tmp_path / "llama.cpp" / ".git").mkdir(parents=True)
    out = run(FAIL_BUILD="1")
    assert "Building llama.cpp's llama-perplexity" in out and "needs llama.cpp's llama-perplexity" in out
    assert not dest.exists() and gone((tmp_path / "seen_build_dir.txt").read_text().strip().rsplit("/", 2)[0])
    out = run(code=143, STOP_BUILD="1")  # interrupted mid-build: the TERM trap removes the temporary tree
    assert "Building" in out and "END" not in out and not dest.exists()
    assert gone((tmp_path / "seen_build_dir.txt").read_text().strip().rsplit("/", 2)[0])
    out = run()
    assert f"Built {dest.relative_to(tmp_path).as_posix()}." in out and "END" in out
    assert gone((tmp_path / "seen_build_dir.txt").read_text().strip().rsplit("/", 2)[0])
    assert "SRC=\n" in out  # (emptied by the cleanup)
    # (a stand-in binary: bash on Windows counts a file as executable by its #! line)
    assert dest.read_text().startswith("#!/bin/sh")
    out = run()
    assert "already built" in out and "needs llama.cpp" not in out
    dest.write_text("not a program", encoding="ascii")  # anything else at the destination is left alone
    dest.chmod(0o644)  # (on Linux the file keeps the mode the build gave it; bash on Windows reads the content)
    out = run()
    assert "is there but is not an executable file: left as it is" in out and "needs llama.cpp" in out
    assert dest.read_text() == "not a program" and "Building" not in out
