"""Render on this PC with several GPUs (rulzmusic/renderpool.py): the split, the pool's rounds, failures and loads, with
fake worker processes (ported from RulZ AI Trainer's tests/test_renderhelper_pool.py). No GPU, no network, no model."""
import multiprocessing
import os
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from rulzmusic import renderpool as rp  # noqa: E402


def prompts_of(n):
    return [{"name": f"s{i}", "caption": f"song {i}", "seed": 1000 + i, "seconds": 5} for i in range(n)]


def names(chunk):
    return [p["name"] for p in chunk]


# ---------------------------------------------------------------- the split


def test_equal_split_remainder_and_order():
    assert rp.plan_split(8, [None, None]) == [4, 4]
    assert rp.plan_split(5, [None, None]) == [3, 2]
    assert rp.plan_split(7, [None, None, None]) == [2, 3, 2]
    for n in range(0, 40):
        for k in (1, 2, 3, 4):
            assert sum(rp.plan_split(n, [None] * k)) == n


def test_shares_follow_measured_speed():
    assert rp.plan_split(8, [1.0, 3.0]) == [6, 2]  # the second GPU is 3x slower
    assert rp.plan_split(8, [3.0, 1.0]) == [2, 6]


def test_an_unmeasured_gpu_gets_the_mean_of_the_measured_ones():
    assert rp.plan_split(12, [1.0, None, 3.0]) == [7, 3, 2]  # as if it ran at 2.0
    assert rp.plan_split(12, [2.0, 2.0, 2.0]) == rp.plan_split(12, [2.0, None, 2.0])


def test_every_gpu_takes_a_song_when_there_are_enough_and_the_fastest_when_there_are_few():
    assert 0 not in rp.plan_split(6, [1.0, 50.0, 1.0])
    assert rp.plan_split(2, [3.0, 1.0, 2.0]) == [0, 1, 1]
    assert rp.plan_split(1, [None, None, None]) == [1, 0, 0]
    assert rp.plan_split(0, [1.0, 2.0]) == [0, 0]
    assert rp.plan_split(5, []) == []


def test_probe_map_is_fixed_and_equal_in_device_order():
    assert rp.fixed_sizes(5, 2) == [3, 2] and rp.fixed_sizes(2, 3) == [1, 1, 0] and rp.fixed_sizes(4, 1) == [4]
    assert rp.fixed_sizes(0, 2) == [0, 0] and rp.fixed_sizes(3, 0) == []


def test_warm_up_render_is_not_timed_and_speeds_are_averaged():
    s = rp.Slot("cuda:0")
    s.measure("sample", 50.0, 10)  # the first render of a worker warms up
    assert s.rates == {}
    s.measure("sample", 10.0, 10)
    assert s.rates["sample"] == pytest.approx(1.0)
    s.measure("sample", 30.0, 10)
    assert s.rates["sample"] == pytest.approx(2.0)  # EWMA, weight 0.5
    assert "probe" not in s.rates


def test_device_index_and_short_error():
    assert rp.device_index("cuda:3") == 3 and rp.device_index("2") == 2
    with pytest.raises(ValueError):
        rp.device_index("cuda")
    assert rp.short_error("Traceback\n  x\nRuntimeError: CUDA out of memory").startswith("Out of GPU memory.")


# ---------------------------------------------------------------- fake workers


class FakeWorker:
    """Stands in for PoolWorker: scripted per device through fx.script[device]."""

    def __init__(self, fx, device):
        self.fx, self.device = fx, device
        self.pending = None
        self.renders = 0
        self.info = None
        self.killed = self.stopped = self.released = False

    @property
    def sc(self):
        return self.fx.script.setdefault(self.device, {})

    def poll_ready(self):
        self.fx.events.append(("poll_ready", self.device))
        if self.device in self.fx.load_fail:
            raise RuntimeError(self.fx.load_fail[self.device] + "\nTraceback (most recent call last): ...")
        if self.sc.get("never_ready"):
            return False
        self.info = {"gpu": f"Fake {self.device}", "vram_gb": 24.0 if self.device.endswith("1") else 16.0,
                     "uuid": f"GPU-{self.device}"}
        return True

    def submit(self, round_, prompts, lora_state, score):
        if self.sc.get("fail_submit"):
            raise BrokenPipeError("the render process closed its connection")
        self.fx.events.append(("submit", self.device, names(prompts)))
        self.fx.got.append((self.device, names(prompts), lora_state, round_, score))
        self.pending = (list(prompts), score)

    def poll_result(self):
        if self.pending is None:
            return None
        sc = self.sc
        if sc.get("hang") or sc.get("hang_on") == self.renders + 1:
            return None
        if sc.get("during"):
            sc["during"]()
        if sc.get("fail") or sc.get("fail_on") == self.renders + 1:
            self.pending = None
            raise RuntimeError("RuntimeError: boom on " + self.device + "\nTraceback (most recent call last): ...")
        (prompts, score), self.pending = self.pending, None
        self.renders += 1
        renders = [{"name": p["name"], "path": f"/out/{p['name']}@{self.device}.wav", "seconds": float(p["seconds"])}
                   for p in prompts]
        if sc.get("short"):
            renders = renders[:-1]
        records = [{"name": r["name"], "clap": 0.5, "on": self.device} for r in renders] if score else []
        return renders, records, sc.get("sec_per_song", 1.0) * len(prompts)

    def request_stop(self):
        self.stopped = True

    def exited(self):
        return self.stopped and self.sc.get("exits_on_stop", True)

    def kill(self):
        self.killed = True
        if self.fx.on_kill:
            self.fx.on_kill(self)

    def release(self):
        self.released = True


class Fx:
    def __init__(self):
        self.workers, self.events, self.got, self.load_fail, self.script = {}, [], [], {}, {}
        self.spawned = []
        self.on_kill = None

    def spawn(self, spec, device, log_path, stop=None, on_start=None):
        self.events.append(("spawn", device))
        self.spawned.append((device, spec))
        w = FakeWorker(self, device)
        self.workers.setdefault(device, []).append(w)
        if on_start:
            on_start(w)
        return w

    def last(self, device):
        return self.workers[device][-1]

    def labels(self, device):
        return [lab for d, lab, *_ in self.got if d == device]


@pytest.fixture
def fx(monkeypatch):
    f = Fx()
    monkeypatch.setattr(rp, "spawn_worker", f.spawn)
    monkeypatch.setattr(rp, "POLL", 0.001)
    monkeypatch.setattr(rp, "CLOSE_WAIT", 0.1)
    monkeypatch.setattr(rp, "HANG_FLOOR", 0.05)
    return f


def new_pool(tmp_path, devices, stop=None):
    return rp.RenderPool(devices, tmp_path, "t", stop or threading.Event(), stage_factory="m:stage",
                         scorer_factory="m:scorer")


def make_pool(tmp_path, devices, stop=None):
    pool = new_pool(tmp_path, devices, stop)
    pool.load_all({"family": "acestep15"})
    return pool


RND = {"round": 1, "kind": "probe"}


# ---------------------------------------------------------------- pool: loading


def test_workers_load_one_after_another_and_a_failed_one_is_named(fx, tmp_path):
    fx.load_fail["cuda:3"] = "RuntimeError: CUDA out of memory. Tried to allocate 2 GiB"
    pool = new_pool(tmp_path, ["cuda:1", "cuda:3", "cuda:5"])
    loaded = pool.load_all({"family": "acestep15"})
    assert [s.device for s in loaded] == ["cuda:1", "cuda:5"] and pool.ready
    kinds = [(e[0], e[1]) for e in fx.events]
    # the next process starts only after the one before was ready (or failed)
    assert kinds.index(("spawn", "cuda:3")) > kinds.index(("poll_ready", "cuda:1"))
    assert kinds.index(("spawn", "cuda:5")) > kinds.index(("poll_ready", "cuda:3"))
    bad = pool.slots[1]
    assert bad.state == "load_failed" and "Out of GPU memory" in bad.error and fx.last("cuda:3").killed
    assert "cuda:3 did not load" in pool.note() and "Rendering on cuda:1, cuda:5" in pool.note()
    assert [g["state"] for g in pool.snapshot()] == ["ready", "load_failed", "ready"]
    assert pool.gpus() == [{"device": "cuda:1", "name": "Fake cuda:1", "uuid": "GPU-cuda:1", "vram_gb": 24.0},
                           {"device": "cuda:5", "name": "Fake cuda:5", "uuid": "GPU-cuda:5", "vram_gb": 16.0}]
    # what a worker is told to load: the factories by name, and the prepare
    dev, spec = fx.spawned[0]
    assert spec["stage_factory"] == "m:stage" and spec["scorer_factory"] == "m:scorer"
    assert spec["renderer"] == rp.DEFAULT_RENDERER and spec["prepare"] == {"family": "acestep15"}


def test_no_gpu_loads(fx, tmp_path):
    fx.load_fail.update({"cuda:0": "boom0", "cuda:1": "boom1"})
    pool = new_pool(tmp_path, ["cuda:0", "cuda:1"])
    assert pool.load_all({}) == [] and not pool.live and not pool.ready and pool.gpus() == []


def test_a_load_that_never_finishes_times_out(fx, tmp_path, monkeypatch):
    monkeypatch.setattr(rp, "LOAD_TIMEOUT", 0.05)
    fx.script["cuda:0"] = {"never_ready": True}
    pool = new_pool(tmp_path, ["cuda:0", "cuda:1"])
    assert [s.device for s in pool.load_all({})] == ["cuda:1"]
    assert "did not load within" in pool.slots[0].error and fx.last("cuda:0").killed


def test_stop_during_a_load_raises_stopping_and_kills(fx, tmp_path):
    fx.script["cuda:0"] = {"never_ready": True}
    stop = threading.Event()
    threading.Timer(0.05, stop.set).start()
    pool = new_pool(tmp_path, ["cuda:0"], stop)
    with pytest.raises(rp.Stopping):
        pool.load_all({})
    assert fx.last("cuda:0").killed


# ---------------------------------------------------------------- pool: rounds


def test_lora_state_and_round_go_to_every_worker_and_results_come_back_in_prompt_order(fx, tmp_path):
    pool = make_pool(tmp_path, ["cuda:0", "cuda:1", "cuda:2"])
    state = object()
    res = pool.run_round(RND, prompts_of(7), state, "probe", 60)
    assert isinstance(res, rp.RoundResult)
    assert [r["name"] for r in res.renders] == [f"s{i}" for i in range(7)]
    assert [r["name"] for r in res.records] == [f"s{i}" for i in range(7)]  # scored by the workers, in prompt order
    assert [r["on"] for r in res.records] == ["cuda:0"] * 3 + ["cuda:1"] * 2 + ["cuda:2"] * 2  # contiguous, device order
    assert all(g[2] is state and g[3] is RND and g[4] is True for g in fx.got)  # the same state object, one fetch
    assert [s.state for s in pool.slots] == ["ready"] * 3 and res.seconds >= 0


def test_a_sample_round_is_not_scored_and_has_no_records(fx, tmp_path):
    pool = make_pool(tmp_path, ["cuda:0", "cuda:1"])
    res = pool.run_round({"round": 2}, prompts_of(4), b"x", "sample", 60)
    assert res.records == [] and [r["name"] for r in res.renders] == ["s0", "s1", "s2", "s3"]
    assert all(g[4] is False for g in fx.got)


def test_speed_shares_after_the_warm_up(fx, tmp_path):
    pool = make_pool(tmp_path, ["cuda:0", "cuda:1"])
    fx.script["cuda:0"] = {"sec_per_song": 1.0}
    fx.script["cuda:1"] = {"sec_per_song": 3.0}
    for _ in range(2):  # round 1 is the warm-up (equal split), round 2 measures
        pool.run_round(RND, prompts_of(8), b"lora", "sample", 60)
    assert fx.got[0][1] == ["s0", "s1", "s2", "s3"] and fx.got[1][1] == ["s4", "s5", "s6", "s7"]  # first GPU first
    n_before = len(fx.got)
    res = pool.run_round(RND, prompts_of(8), b"lora", "sample", 60)
    third = fx.got[n_before:]
    assert {d: len(lab) for d, lab, *_ in third} == {"cuda:0": 6, "cuda:1": 2}  # sized by measured seconds per song
    assert [r["name"] for r in res.renders] == [f"s{i}" for i in range(8)]
    assert pool.snapshot()[0]["sec_per_song"] == pytest.approx(1.0)
    assert pool.snapshot()[1]["sec_per_song"] == pytest.approx(3.0)


def test_probe_rounds_use_the_fixed_map_whatever_the_speeds(fx, tmp_path):
    pool = make_pool(tmp_path, ["cuda:0", "cuda:1"])
    fx.script["cuda:0"] = {"sec_per_song": 1.0}
    fx.script["cuda:1"] = {"sec_per_song": 9.0}
    for _ in range(4):
        pool.run_round(RND, prompts_of(5), b"x", "probe", 60)
    per_round = [fx.got[i:i + 2] for i in range(0, 8, 2)]
    for rnd in per_round:
        assert [(d, lab) for d, lab, *_ in rnd] == [("cuda:0", ["s0", "s1", "s2"]), ("cuda:1", ["s3", "s4"])]
    assert pool.slots[1].rates.get("probe") and pool.slots[0].rates.get("probe")  # measured, yet never used for probes


def test_one_worker_failing_mid_round_is_dropped_and_its_chunk_dealt_again(fx, tmp_path):
    pool = make_pool(tmp_path, ["cuda:0", "cuda:1"])
    fx.script["cuda:1"] = {"fail": True}
    res = pool.run_round(RND, prompts_of(6), b"p", "probe", 60)
    assert fx.labels("cuda:0") == [["s0", "s1", "s2"], ["s3", "s4", "s5"]]  # its own chunk, then the other's
    assert [r["name"] for r in res.renders] == [f"s{i}" for i in range(6)]  # still in prompt order
    assert [r["on"] for r in res.records] == ["cuda:0"] * 6
    assert fx.last("cuda:1").killed and pool.slots[1].state == "dropped" and "boom on cuda:1" in pool.slots[1].error
    assert "cuda:1 was dropped" in pool.note() and "Rendering on cuda:0" in pool.note()
    assert [s.device for s in pool.live] == ["cuda:0"]
    pool.run_round(RND, prompts_of(4), b"p", "sample", 60)  # the dropped GPU is not used again
    assert fx.labels("cuda:0")[-1] == ["s0", "s1", "s2", "s3"] and len(fx.workers["cuda:1"]) == 1


def test_a_chunk_in_the_middle_dealt_again_lands_back_in_its_place(fx, tmp_path):
    pool = make_pool(tmp_path, ["cuda:0", "cuda:1", "cuda:2"])
    fx.script["cuda:1"] = {"fail": True}
    res = pool.run_round(RND, prompts_of(9), b"p", "probe", 60)
    assert [r["name"] for r in res.renders] == [f"s{i}" for i in range(9)]
    assert [r["name"] for r in res.records] == [f"s{i}" for i in range(9)]
    assert {r["on"] for r in res.records[3:6]} <= {"cuda:0", "cuda:2"}  # the failed GPU's songs came from the others


def test_a_worker_that_cannot_be_reached_is_dropped_too(fx, tmp_path):
    pool = make_pool(tmp_path, ["cuda:0", "cuda:1"])
    fx.script["cuda:0"] = {"fail_submit": True}
    res = pool.run_round(RND, prompts_of(4), b"p", "sample", 60)
    assert pool.slots[0].state == "dropped" and "closed its connection" in pool.slots[0].error
    assert sorted(j for lab in fx.labels("cuda:1") for j in lab) == ["s0", "s1", "s2", "s3"]
    assert len(res.renders) == 4


def test_a_wrong_sized_answer_counts_as_a_failure(fx, tmp_path):
    pool = make_pool(tmp_path, ["cuda:0", "cuda:1"])
    fx.script["cuda:1"] = {"short": True}
    res = pool.run_round(RND, prompts_of(4), b"p", "probe", 60)
    assert pool.slots[1].state == "dropped" and "wrong number" in pool.slots[1].error
    assert len(res.renders) == 4 and {r["on"] for r in res.records} == {"cuda:0"}


def test_a_chunk_dealt_again_that_fails_again_fails_the_round(fx, tmp_path):
    pool = make_pool(tmp_path, ["cuda:0", "cuda:1", "cuda:2"])
    fx.script["cuda:0"] = {"fail": True}
    fx.script["cuda:1"] = {"fail_on": 2}  # its own chunk renders, the chunk dealt again does not
    reloads = []
    pool.reload = lambda: reloads.append(1) or []
    with pytest.raises(rp.RoundFailed, match="failed again"):
        pool.run_round(RND, prompts_of(6), b"p", "sample", 60)
    # not dealt a third time; fail-fast drains the healthy worker that was still rendering its re-dealt chunk
    assert [s.state for s in pool.slots] == ["dropped", "dropped", "dropped"]
    assert "still rendering" in pool.slots[2].error
    assert all(s.chunk is None for s in pool.slots)
    assert reloads == [1]  # nothing is left: the pool reloads for the next round


def test_every_worker_failing_fails_the_round_and_the_pool_reloads_all_gpus(fx, tmp_path):
    pool = make_pool(tmp_path, ["cuda:0", "cuda:1"])
    fx.script["cuda:0"] = fx.script["cuda:1"] = {"fail": True}
    with pytest.raises(rp.RoundFailed, match="every GPU failed"):
        pool.run_round(RND, prompts_of(4), b"p", "sample", 60)
    # the failed round was followed by a reload of every GPU: two new worker processes each, loaded again
    assert len(fx.workers["cuda:0"]) == 2 and len(fx.workers["cuda:1"]) == 2
    assert all(fx.workers[d][0].killed for d in fx.workers)
    assert [s.state for s in pool.slots] == ["ready", "ready"] and pool.reloads == 1
    fx.script["cuda:0"] = fx.script["cuda:1"] = {}
    res = pool.run_round(RND, prompts_of(2), b"p", "probe", 60)  # the next round works
    assert len(res.renders) == 2


def test_when_the_reload_finds_no_gpu_the_next_round_fails_without_rendering(fx, tmp_path):
    pool = make_pool(tmp_path, ["cuda:0"])
    fx.script["cuda:0"] = {"fail": True}
    with pytest.raises(rp.RoundFailed):
        pool.run_round(RND, prompts_of(2), b"p", "sample", 60)
    fx.load_fail["cuda:0"] = "RuntimeError: gone"  # the reload that ran after the failure had worked; now it will not
    pool.slots[0].state = "dropped"
    n = len(fx.got)
    with pytest.raises(rp.RoundFailed, match="no GPU is left"):
        pool.run_round(RND, prompts_of(2), b"p", "sample", 60)
    assert len(fx.got) == n and not pool.ready


def test_a_redeal_that_would_pass_the_deadline_fails_the_round_at_once(fx, tmp_path):
    pool = make_pool(tmp_path, ["cuda:0", "cuda:1"])
    pool.slots[0].rates["sample"] = pool.slots[1].rates["sample"] = 100.0  # 100 s per song: slow cards
    fx.script["cuda:0"] = {"fail": True}
    with pytest.raises(rp.RoundFailed, match="deadline"):
        pool.run_round(RND, prompts_of(4), b"p", "sample", 60)
    assert len(fx.labels("cuda:1")) == 1  # the chunk was never sent again
    assert [s.device for s in pool.live] == ["cuda:1"]


def test_a_hung_worker_is_killed_at_the_cap_and_its_chunk_dealt_again(fx, tmp_path):
    pool = make_pool(tmp_path, ["cuda:0", "cuda:1"])
    fx.script["cuda:0"] = {"hang": True}
    pool.slots[0].rates["probe"] = 0.001  # measured: its cap is the floor (0.05 s here), far inside the deadline
    t0 = time.time()
    res = pool.run_round(RND, prompts_of(4), b"p", "probe", 60)
    assert 0.04 < time.time() - t0 < 5
    assert fx.last("cuda:0").killed and pool.slots[0].state == "dropped" and "did not answer" in pool.slots[0].error
    assert fx.labels("cuda:1") == [["s2", "s3"], ["s0", "s1"]]
    assert [r["name"] for r in res.renders] == ["s0", "s1", "s2", "s3"]


def test_the_cap_is_three_times_the_expected_seconds_but_not_past_the_deadline(fx, tmp_path, monkeypatch):
    pool = make_pool(tmp_path, ["cuda:0"])
    prompts = prompts_of(10)
    pool.slots[0].rates["sample"] = 0.001
    monkeypatch.setattr(pool, "clock", lambda: 1000.0)

    def hang_after(deadline):
        pool._send([(pool.slots[0], list(range(10)))], prompts, RND, b"p", "sample", 90.0, 1000.0 + deadline)
        out = pool.slots[0].hang_at - 1000.0
        pool.slots[0].chunk = None
        return out

    assert hang_after(90.0) == pytest.approx(rp.HANG_FLOOR)  # expected 0.01 s: the floor
    pool.slots[0].rates["sample"] = 1e6
    assert hang_after(90.0) == pytest.approx(90.0)  # 3x expected is far more: the deadline caps it
    pool.slots[0].rates["sample"] = 1.0
    monkeypatch.setattr(rp, "HANG_FLOOR", 1.0)
    assert hang_after(90.0) == pytest.approx(30.0)  # 3 x 10 s
    assert hang_after(5.0) == pytest.approx(5.0)  # and never past the round's end (claim + deadline)


def test_stop_during_a_round_kills_what_is_rendering(fx, tmp_path):
    stop = threading.Event()
    pool = make_pool(tmp_path, ["cuda:0", "cuda:1"], stop)
    fx.script["cuda:0"] = fx.script["cuda:1"] = {"hang": True}
    threading.Timer(0.05, stop.set).start()
    with pytest.raises(rp.Stopping):
        pool.run_round(RND, prompts_of(4), b"p", "sample", 60)
    assert all(w.killed for ws in fx.workers.values() for w in ws)  # drained before leaving


def test_drain_kills_a_worker_that_still_has_a_chunk(fx, tmp_path):
    pool = make_pool(tmp_path, ["cuda:0"])
    pool.slots[0].chunk = [0, 1]
    pool.drain()
    assert fx.last("cuda:0").killed and pool.slots[0].state == "dropped" and pool.slots[0].chunk is None


def test_close_asks_every_worker_then_kills_the_ones_that_stay(fx, tmp_path):
    pool = make_pool(tmp_path, ["cuda:0", "cuda:1"])
    fx.script["cuda:1"] = {"exits_on_stop": False}
    t0 = time.time()
    pool.close()
    assert time.time() - t0 < 3
    a, b = fx.last("cuda:0"), fx.last("cuda:1")
    assert a.stopped and b.stopped and b.killed and a.released and b.released


def test_close_has_a_five_second_default_deadline():
    assert rp.CLOSE_WAIT == 5.0


def test_a_round_with_an_unknown_kind_or_past_deadline_is_refused(fx, tmp_path):
    pool = make_pool(tmp_path, ["cuda:0"])
    with pytest.raises(ValueError):
        pool.run_round(RND, prompts_of(1), b"p", "other", 60)
    with pytest.raises(rp.RoundFailed, match="deadline passed"):
        pool.run_round(RND, prompts_of(1), b"p", "sample", 60, claim=pool.clock() - 100)
    assert fx.got == []


# ---------------------------------------------------------------- amendment 2: a split round equals an unsplit one


class SeededStage:
    """A fake render-only stage: a song's audio depends only on its prompt and its own seed, never on its position in
    the call (ACE-Step seeds every generate_audio call; Stable Audio 3 seeds every adapted_wave)."""

    def render(self, prompts):
        return [{"name": p["name"], "seed": p["seed"], "audio": (p["seed"] * 31 + len(p["caption"])) % 997}
                for p in prompts]


def real_audio(prompts):
    return {r["name"]: (r["seed"], r["audio"]) for r in SeededStage().render(prompts)}


def test_split_probe_round_equals_the_unsplit_round(fx, tmp_path, monkeypatch):
    prompts = prompts_of(11)
    unsplit = real_audio(prompts)

    produced = []  # (device, seed per prompt) as each worker's stage rendered it

    def poll_result(self):
        if self.pending is None:
            return None
        chunk, score = self.pending
        self.pending = None
        audio = SeededStage().render(chunk)
        produced.append((self.device, [(r["name"], r["seed"]) for r in audio]))
        renders = [{"name": r["name"], "path": f"/o/{r['name']}.wav", "seconds": 5.0, "audio": r["audio"],
                    "seed": r["seed"]} for r in audio]
        return renders, [{"name": r["name"]} for r in audio], 1.0

    monkeypatch.setattr(FakeWorker, "poll_result", poll_result)
    pool = make_pool(tmp_path, ["cuda:0", "cuda:1", "cuda:2"])
    res = pool.run_round(RND, prompts, b"s", "probe", 60)
    assert len({d for d, _ in produced}) == 3  # it really was split
    split = {r["name"]: (r["seed"], r["audio"]) for r in res.renders}
    assert split == unsplit  # every song's seed and audio equal the unsplit round's
    for d, seeds in produced:  # each worker rendered each song with that song's own seed
        assert all(seed == 1000 + int(name[1:]) for name, seed in seeds)
    assert [r["name"] for r in res.renders] == [p["name"] for p in prompts]


# ---------------------------------------------------------------- the worker process loop (over a real pipe, no process)


class RecordingRenderer:
    instances = []

    def __init__(self, stage_factory, scorer_factory, device):
        self.args = (stage_factory, scorer_factory, device)
        self.calls, self.closed = [], False
        RecordingRenderer.instances.append(self)

    def load(self, prepare):
        self.calls.append(("load", prepare))
        if prepare and prepare.get("explode"):
            raise RuntimeError("CUDA out of memory in load")
        return {"gpu": "Fake GPU", "vram_gb": 12.0, "uuid": "GPU-1234", "extra": 1}

    def render(self, round_, prompts, lora_state):
        self.calls.append(("render", round_, names(prompts), lora_state))
        if round_.get("explode"):
            raise RuntimeError("render blew up")
        return [{"name": p["name"], "path": f"/o/{p['name']}.wav", "seconds": 5.0} for p in prompts]

    def score(self, round_, renders):
        self.calls.append(("score", [r["name"] for r in renders]))
        return [{"name": r["name"], "ok": True} for r in renders]

    def close(self):
        self.closed = True


def fake_resolve(spec):
    return {"m:renderer": RecordingRenderer, "m:stage": "STAGE", "m:scorer": "SCORER"}[spec]


def run_loop_in_thread():
    parent, child = multiprocessing.Pipe()
    RecordingRenderer.instances = []
    t = threading.Thread(target=rp.worker_loop, args=(child, fake_resolve), daemon=True)
    t.start()
    return parent, t


def recv(conn, timeout=5):
    assert conn.poll(timeout), "the worker did not answer"
    return conn.recv()


def test_worker_loop_loads_renders_scores_and_closes():
    conn, t = run_loop_in_thread()
    conn.send(("load", {"renderer": "m:renderer", "stage_factory": "m:stage", "scorer_factory": "m:scorer",
                        "prepare": {"family": "x"}}))
    msg = recv(conn)
    assert msg == ("loaded", {"gpu": "Fake GPU", "vram_gb": 12.0, "uuid": "GPU-1234"})
    r = RecordingRenderer.instances[0]
    assert r.args == ("STAGE", "SCORER", "cuda:0")  # the one card the process sees
    conn.send(("round", 7, {"round": 3}, prompts_of(2), b"lora", True))
    tag, job, renders, records, seconds = recv(conn)
    assert (tag, job) == ("done", 7) and [x["name"] for x in renders] == ["s0", "s1"] and records[1]["ok"]
    assert r.calls[-2:] == [("render", {"round": 3}, ["s0", "s1"], b"lora"), ("score", ["s0", "s1"])]
    conn.send(("round", 8, {"round": 4}, prompts_of(1), b"lora", False))  # a sample round: no score
    tag, job, renders, records, seconds = recv(conn)
    assert records == [] and not any(c[0] == "score" for c in r.calls[3:])
    conn.send(("stop",))
    t.join(5)
    assert not t.is_alive() and r.closed


def test_worker_loop_reports_errors_as_text_and_keeps_serving_after_a_failed_round():
    conn, t = run_loop_in_thread()
    conn.send(("load", {"renderer": "m:renderer", "stage_factory": "m:stage", "scorer_factory": "m:scorer",
                        "prepare": {}}))
    assert recv(conn)[0] == "loaded"
    conn.send(("round", 1, {"explode": True}, prompts_of(1), b"", True))
    msg = recv(conn)
    assert msg[0] == "error" and msg[1] == 1 and "render blew up" in msg[2]
    conn.send(("round", 2, {}, prompts_of(1), b"", True))
    assert recv(conn)[0] == "done"
    conn.send(("stop",))
    t.join(5)


def test_worker_loop_load_failure_is_sent_and_ends_the_worker():
    conn, t = run_loop_in_thread()
    conn.send(("load", {"renderer": "m:renderer", "stage_factory": "m:stage", "scorer_factory": "m:scorer",
                        "prepare": {"explode": True}}))
    msg = recv(conn)
    assert msg[0] == "error" and msg[1] is None and "out of memory" in msg[2]
    t.join(5)
    assert not t.is_alive() and RecordingRenderer.instances[0].closed


def test_worker_loop_ends_when_the_parent_goes_away():
    conn, t = run_loop_in_thread()
    conn.close()
    t.join(5)
    assert not t.is_alive()


def test_resolve_spec():
    assert rp.resolve_spec("os.path:join") is os.path.join
    assert rp.resolve_spec("os:path.join") is os.path.join
    with pytest.raises(ValueError):
        rp.resolve_spec("nocolon")


# ---------------------------------------------------------------- the parent's end of a real worker process (no torch)


class ProcRenderer:
    """Renderer for a real child process: records the GPU environment it was started with."""

    def __init__(self, stage_factory, scorer_factory, device):
        self.device = device

    def load(self, prepare):
        return {"gpu": f"order={os.environ.get('CUDA_DEVICE_ORDER')} visible={os.environ.get('CUDA_VISIBLE_DEVICES')}",
                "vram_gb": 1.0, "uuid": "GPU-test"}

    def render(self, round_, prompts, lora_state):
        return [{"name": p["name"], "path": f"/o/{p['name']}.wav", "seconds": 1.0, "state": lora_state}
                for p in prompts]

    def score(self, round_, renders):
        return [{"name": r["name"]} for r in renders]

    def close(self):
        pass


def test_a_real_worker_process_loads_renders_and_stops(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parent))
    pool = rp.RenderPool(["cuda:1"], tmp_path, "real", threading.Event(), stage_factory="os:getcwd",
                         scorer_factory="os:getcwd", renderer="test_render_pool:ProcRenderer")
    try:
        loaded = pool.load_all({"family": "acestep15"})
        assert [s.device for s in loaded] == ["cuda:1"]
        assert pool.slots[0].name == "order=PCI_BUS_ID visible=1" and pool.slots[0].uuid == "GPU-test"
        res = pool.run_round(RND, prompts_of(3), b"state-bytes", "probe", 60)
        assert [r["name"] for r in res.renders] == ["s0", "s1", "s2"] and res.renders[0]["state"] == b"state-bytes"
        assert [r["name"] for r in res.records] == ["s0", "s1", "s2"]
        proc = pool.slots[0].worker.proc
        pool.close(wait=10)
        assert proc.poll() is not None
    finally:
        pool.kill_all()


def test_adopt_process_never_raises_on_a_bad_handle():
    class Bad:
        _handle = "not a handle"

    assert rp.adopt_process(Bad()) in (True, False)
