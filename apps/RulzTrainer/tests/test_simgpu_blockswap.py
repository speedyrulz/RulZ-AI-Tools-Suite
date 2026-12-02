"""RulZ code that reads a fake torch.cuda (tests/simgpu.py), after Fizgig (Apache 2.0).

Every test names what breaking its target would look like. Not driven here: trainer.py's verify_round is a closure
inside the Trainer's calibration method (it needs the model, step_once, keep_counts, free_cuda ...), so the OOM test
below drives the real checkpointing.verify_kept_counts / verify_outcomes with a runner that mirrors verify_round's
accounting instead.
"""
import sys
from types import SimpleNamespace

import psutil
import pytest
import torch
from torch import nn

from simgpu import GIB, SimGPU
from rulztrainer import checkpointing, measured, multigpu, oom_recovery, renderhelper
from rulztrainer.blockswap import BlockSwap
from rulztrainer.config import TrainConfig
import webui


def test_fake_card_accounting_devices_and_streams():
    # Guards the fake itself: the tests below are only as good as it is.
    original = torch.cuda.is_available
    sim = SimGPU([("RTX 5060 Ti", 16), ("RTX 5090", 32, (12, 0))])
    with sim.use():
        assert torch.cuda.device_count() == 2 and torch.cuda.get_device_name(1) == "RTX 5090"
        assert torch.cuda.get_device_capability(1) == (12, 0) and torch.cuda.get_device_capability(0) == (8, 9)
        props = torch.cuda.get_device_properties(1)
        assert (props.major, props.minor) == (12, 0) and props.multi_processor_count > 0
        sim.allocate(3 * GIB, "cuda:1")
        assert torch.cuda.mem_get_info(torch.device("cuda:1")) == (29 * GIB, 32 * GIB)
        assert torch.cuda.memory_reserved(1) == torch.cuda.memory_allocated(1) == 3 * GIB
        sim.free(GIB, 1)
        assert torch.cuda.max_memory_allocated(1) == 3 * GIB
        torch.cuda.reset_peak_memory_stats(1)
        assert torch.cuda.max_memory_allocated(1) == 2 * GIB
        with pytest.raises(torch.cuda.OutOfMemoryError):
            sim.allocate(31 * GIB, 1)
        assert torch.cuda.memory_stats(1)["num_ooms"] == 1 and torch.cuda.memory_stats(0)["num_ooms"] == 0
        # current_device follows set_device and the device() context manager
        assert torch.cuda.current_device() == 0
        with torch.cuda.device(1):
            assert torch.cuda.current_device() == 1
            assert torch.cuda.mem_get_info()[1] == 32 * GIB  # no argument: the current card
        assert torch.cuda.current_device() == 0
        torch.cuda.set_device("cuda:1")
        assert torch.cuda.current_device() == 1
        stream = torch.cuda.Stream(torch.device("cuda:0"))
        with torch.cuda.stream(stream):
            assert torch.cuda.current_device() == 0
        assert torch.cuda.current_device() == 1
        event = stream.record_event()
        assert isinstance(event, torch.cuda.Event) and event.query() and event.recorded_on is stream
        assert torch.cuda.current_stream(1).device == torch.device("cuda:1")
    assert torch.cuda.is_available is original


def test_measured_fit_plans_block_swap_from_the_card_it_reads():
    # measured.fit on a run that swapped 8 of 28 blocks of 0.45 GiB, one step needing 11.8 GiB. The card size is what
    # the fake reports. Hand-worked: 16 GiB leaves 14.0 for the step (margin 1.5 + spare 0.5 kept free); the step
    # needs 15.4 - 0.45 * n, so n = 4 is the fewest that fits; 32 GiB (3.06 kept free) fits it with none swapped.
    # Breaking fit (card size ignored, margin dropped, adjustment sign flipped) changes the 4 or the 0.
    cfg = TrainConfig(model_arch="krea2")
    run = {"block_swap": 8, "adapter_gb": 1.0, "step_gb": 11.8, "peak_gb": 13.0, "card_gb": 16.0, "kept_blocks": 2,
           "block_gb": [0.45] * 28, "step_from": "peak"}
    want = {**measured.settings(cfg), "quant": "int8"}
    kw = dict(per_block_gb=13.5 / 28, max_swap=27, blocks=28, adapter_gb=1.0)
    with SimGPU([("RTX 5060 Ti", 16), ("RTX 5090", 32)]).use():
        vram = [torch.cuda.mem_get_info(i)[1] / GIB for i in range(2)]
        small = measured.fit(run, want, vram=vram[0], **kw)
        large = measured.fit(run, want, vram=vram[1], **kw)
    assert vram == [16.0, 32.0]
    assert small["swap"] == 4 and small["blocks_from"] == "measured" and not small["tight"]
    assert small["saved_gb"] == pytest.approx(1.8) and small["need_gb"] == pytest.approx(13.6)
    assert large["swap"] == 0 and large["saved_gb"] == 0.0


def test_measured_fit_counts_blocks_in_flight_when_the_run_swapped_none():
    # A run that swapped nothing (no block in flight) at 14.5 GiB on a 16 GiB card (14.0 usable): swapping n blocks
    # also puts min(n, INFLIGHT_BLOCKS) of them on the GPU at a time, so the step needs 14.5 - 0.45 n + 0.45 min(n, 2)
    # = 14.5 for n <= 2, 14.05 at n = 3, 13.6 at n = 4. Hand-worked answer: 4. If the in-flight term were dropped or
    # one block short, fit would answer 2 or 3.
    cfg = TrainConfig(model_arch="krea2")
    run = {"block_swap": 0, "adapter_gb": 1.0, "step_gb": 14.5, "peak_gb": 14.9, "card_gb": 16.0, "kept_blocks": 0,
           "block_gb": [0.45] * 28, "step_from": "peak"}
    want = {**measured.settings(cfg), "quant": "int8"}
    with SimGPU([("RTX 5060 Ti", 16)]).use():
        plan = measured.fit(run, want, vram=torch.cuda.mem_get_info()[1] / GIB, per_block_gb=13.5 / 28,
                            max_swap=27, blocks=28, adapter_gb=1.0)
    assert plan["swap"] == 4 and plan["need_gb"] == pytest.approx(13.6)


def test_list_gpus_reads_names_and_sizes_from_unequal_cards(monkeypatch):
    # renderhelper.list_gpus: sizes and names from the card properties, free memory from nvidia-smi matched by PCI bus.
    # Breaking it (wrong index, sizes in the wrong unit, bus matching off by one) changes a name, total or free value.
    smi = "00000000:01:00.0, 12288\n00000000:02:00.0, 30720\n"
    monkeypatch.setattr(renderhelper.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=smi))
    with SimGPU([("RTX 5060 Ti", 16), ("RTX 5090", 32)]).use():
        gpus = renderhelper.list_gpus()
    assert gpus == [{"index": 0, "name": "RTX 5060 Ti", "total_gb": 16.0, "free_gb": 12.0},
                    {"index": 1, "name": "RTX 5090", "total_gb": 32.0, "free_gb": 30.0}]


def test_load_renderer_selects_the_named_card(monkeypatch):
    # renderhelper.load_renderer sets the device, then reads that card's properties. Breaking it (properties of card 0,
    # no set_device) reports the 5060 Ti or leaves current_device at 0.
    import rulztrainer.archs as archs
    import rulztrainer.probeworker as probeworker
    monkeypatch.setattr(archs, "get_arch", lambda cfg: SimpleNamespace(resolve_for_config=lambda c: None))
    monkeypatch.setattr(probeworker, "Renderer", lambda cfg_dict, model_dir, device: ("renderer", device))
    with SimGPU([("RTX 5060 Ti", 16), ("RTX 5090", 32)]).use():
        renderer, info = renderhelper.load_renderer({"model_arch": "krea2"}, "cuda:1")
        assert torch.cuda.current_device() == 1
    assert renderer == ("renderer", "cuda:1") and info == {"gpu": "RTX 5090", "vram_gb": 32.0}


def test_multigpu_memory_summary_and_devices_for_two_unequal_cards():
    # gpu_memory_summary reads each named card's own allocation; norm_device("cuda") follows the current device;
    # _device_ctx makes the card current inside the block. Breaking them: both cards read as card 0 (1.00 twice),
    # "cuda" stays cuda:0 after set_device(1), or the context leaves card 0 current.
    sim = SimGPU([("RTX 5060 Ti", 16), ("RTX 5090", 32)])
    with sim.use():
        sim.allocate(1 * GIB, "cuda:0")
        sim.allocate(5 * GIB, "cuda:1")
        assert multigpu.gpu_memory_summary(["cuda:0", "cuda:1", "cpu"]) == "cuda:0 1.07 GB, cuda:1 5.37 GB"
        assert multigpu.norm_device("cuda") == "cuda:0"
        torch.cuda.set_device(1)
        assert multigpu.norm_device("cuda") == "cuda:1" and multigpu.norm_device("cuda:0") == "cuda:0"
        torch.cuda.set_device(0)
        with multigpu._device_ctx("cuda:1"):
            assert torch.cuda.current_device() == 1
        assert torch.cuda.current_device() == 0
        assert webui._gpus() == ["cuda:0", "cuda:1"]


def test_compile_cache_name_is_per_gpu_model_and_capability(monkeypatch):
    # compiling.cache_name reads the named card's name and capability. Breaking it (device 0's, or no capability)
    # gives both cards the same file name.
    import rulztrainer.compiling as compiling
    monkeypatch.setitem(sys.modules, "triton", SimpleNamespace(__version__="3.1.0"))
    with SimGPU([("NVIDIA GeForce RTX 4060 Ti", 16, (8, 9)), ("NVIDIA GeForce RTX 5090", 32, (12, 0))]).use():
        a, b = compiling.cache_name("cuda:0"), compiling.cache_name("cuda:1")
    assert "NVIDIA-GeForce-RTX-4060-Ti-sm89" in a and "NVIDIA-GeForce-RTX-5090-sm120" in b


def _swap_model():
    model = nn.Module()
    model.layers = nn.ModuleList([nn.Linear(4, 4).requires_grad_(False) for _ in range(2)])  # 80 bytes per block
    return model


def _pin_env(monkeypatch, available):
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=available))
    monkeypatch.setattr(BlockSwap, "_place_rest", lambda self: None)


def test_low_host_ram_leaves_weights_pageable(monkeypatch, caplog):
    # BlockSwap._enough_ram_to_pin: with 1 GiB available (under the weights plus PIN_HEADROOM_GB) nothing is pinned.
    # Breaking it (ignoring free RAM) calls pin_memory, which fails this test.
    _pin_env(monkeypatch, GIB)
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: pytest.fail("low RAM must prevent pinning"))
    with SimGPU([("RTX 5060 Ti", 16)]).use(), caplog.at_level("WARNING", logger="rulztrainer"):
        swap = BlockSwap(_swap_model(), [0, 1], "cuda:0", prefetch=False)
    assert swap.bytes == 160 and swap.pinned_bytes == 0 and not swap.pinned
    assert "not pinning" in caplog.text


def test_plenty_of_ram_pins_every_swapped_weight_and_makes_the_stream_on_its_card(monkeypatch):
    # With 64 GiB available all four tensors (2 blocks x weight+bias) are pinned. The prefetch stream is created on the
    # swap's own card. Breaking it: pinned_bytes short of bytes, or a stream made on card 0 / none.
    _pin_env(monkeypatch, 64 * GIB)
    pinned = []
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: pinned.append(self.numel()) or self)
    with SimGPU([("RTX 5060 Ti", 16), ("RTX 5090", 32)]).use():
        swap = BlockSwap(_swap_model(), [0, 1], "cuda:1", prefetch=True)
    assert len(pinned) == 4 and swap.pinned and swap.pinned_bytes == swap.bytes == 160
    assert swap.stream is not None and swap.stream.device == torch.device("cuda:1")


def test_pin_failure_falls_back_to_pageable_for_the_rest(monkeypatch, caplog):
    # The pin_failed RuntimeError fallback: pinning raises on the second tensor, so only the first (64 bytes) counts as
    # pinned, pin_memory is not retried, every weight still ends up in swap.bytes, pinned is False and a warning is
    # logged. Breaking it: the RuntimeError escapes, pin_memory is tried again for later tensors (calls == 2), or
    # pinned wrongly reads True.
    _pin_env(monkeypatch, 64 * GIB)
    calls = []

    def flaky(self):
        calls.append(1)
        if len(calls) > 1:
            raise RuntimeError("CUDA error: out of memory (pinned)")
        return self

    monkeypatch.setattr(torch.Tensor, "pin_memory", flaky)
    with SimGPU([("RTX 5060 Ti", 16)]).use(), caplog.at_level("WARNING", logger="rulztrainer"):
        swap = BlockSwap(_swap_model(), [0, 1], "cuda:0", prefetch=False)
    assert len(calls) == 2
    assert swap.pinned_bytes == 64 and swap.bytes == 160 and not swap.pinned
    assert "pinning failed" in caplog.text


def test_fake_oom_drives_per_card_verification_and_recovery():
    # Drives the real checkpointing.verify_kept_counts, verify_outcomes and oom_recovery.classify; only the round
    # runner (what trainer.py's verify_round does around step_once) is mirrored, because verify_round cannot be
    # reached without a model. Per-card OOM counts come from the fake. Breaking verify_outcomes (an OOM blamed on
    # every card, or a card's own num_ooms delta ignored) fails the attempts[1] or result assertions; breaking
    # classify makes the "gpu" assertion fail.
    sim = SimGPU([("RTX 5060 Ti", 16), ("RTX 4060 Ti", 16)])
    attempts = []
    with sim.use():
        def verify(counts, searching):
            attempts.append(dict(counts))
            before = {d: torch.cuda.memory_stats(d)["num_ooms"] for d in counts}
            oom = False
            try:
                # GPU 0's capacity and verification margin permit 7; GPU 1 fits all 10.
                for d, count in counts.items():
                    sim.allocate(count * (2 if d == "cuda:0" else 1) * GIB, d)
            except torch.OutOfMemoryError as exc:
                oom = True
                assert oom_recovery.classify(f"{type(exc).__name__}: {exc}") == "gpu"
            stats = {d: (torch.cuda.max_memory_reserved(d), 0, 16 * GIB,
                         torch.cuda.memory_stats(d)["num_ooms"] - before[d]) for d in counts}
            outcome = checkpointing.verify_outcomes(searching, stats, oom)
            for d in counts:
                sim.free(torch.cuda.memory_allocated(d), d)
                torch.cuda.reset_peak_memory_stats(d)
            return outcome

        result = checkpointing.verify_kept_counts({"cuda:0": 10, "cuda:1": 10},
                                                  {"cuda:0": 3, "cuda:1": 3}, verify, max_rounds=10)
    assert attempts[0] == {"cuda:0": 10, "cuda:1": 10}
    assert attempts[1]["cuda:1"] == 10  # aborted GPU's result was undetermined
    assert result == {"cuda:0": 7, "cuda:1": 10}
