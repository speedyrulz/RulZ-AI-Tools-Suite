"""CPU-only memory planning tests, after Fizgig (Apache 2.0)."""
import math
from types import SimpleNamespace

import psutil
import pytest
import torch
from torch import nn

from simgpu import GIB, SimGPU
from rulztrainer import checkpointing, multigpu, oom_recovery, runplan
from rulztrainer.blockswap import BlockSwap
from rulztrainer.config import TrainConfig
from rulztrainer.measured import INFLIGHT_BLOCKS
import webui


def test_card_accounting_and_restoration():
    original = torch.cuda.is_available
    sim = SimGPU([("RTX 5060 Ti", 16), ("RTX 4060 Ti", 16)])
    with sim.use():
        assert torch.cuda.device_count() == 2 and torch.cuda.get_device_name(1) == "RTX 4060 Ti"
        sim.allocate(3 * GIB, "cuda:1")
        assert torch.cuda.mem_get_info(torch.device("cuda:1")) == (13 * GIB, 16 * GIB)
        assert torch.cuda.memory_reserved(1) == torch.cuda.memory_allocated(1) == 3 * GIB
        sim.free(GIB, 1)
        assert torch.cuda.max_memory_allocated(1) == 3 * GIB
        torch.cuda.reset_peak_memory_stats(1)
        assert torch.cuda.max_memory_allocated(1) == 2 * GIB
        with pytest.raises(torch.cuda.OutOfMemoryError):
            sim.allocate(15 * GIB, 1)
        assert torch.cuda.memory_stats(1)["num_ooms"] == 1
        assert torch.cuda.memory_stats(0)["num_ooms"] == 0
        assert multigpu.gpu_memory_summary(["cuda:0", "cuda:1"]) == "cuda:0 0.00 GB, cuda:1 2.15 GB"
    assert torch.cuda.is_available is original


def test_krea_fit_counts_inflight_for_card_sizes():
    cfg = TrainConfig(model_arch="krea2")
    with SimGPU([("RTX 5060 Ti", 16), ("RTX 5090", 32)]).use():
        sizes = [torch.cuda.get_device_properties(i).total_memory / GIB for i in range(2)]
        small = webui.block_swap_fit(cfg, sizes[0], "int8", adapter_gb=0.0)
        large = webui.block_swap_fit(cfg, sizes[1], "int8", adapter_gb=0.0)
    per = 13.5 / 28
    over = 13.5 + webui.STEP_HEADROOM_GB - sizes[0]
    assert INFLIGHT_BLOCKS == 2
    assert small == (math.ceil(over / per) + 2, pytest.approx(per * (math.ceil(over / per) + 2)), False)
    assert large == (0, 0.0, False)


def test_meta_adapter_count_changes_card_plan():
    cfg = TrainConfig(model_arch="krea2", lora_rank=64)
    extra = runplan.adapter_extra_gb(cfg)
    assert extra > 0
    with SimGPU([("RTX 5060 Ti", 16)]).use():
        size = torch.cuda.get_device_properties(0).total_memory / GIB
        counted = webui.block_swap_fit(cfg, size, "int8")
        omitted = webui.block_swap_fit(cfg, size, "int8", adapter_gb=0.0)
    assert counted == webui.block_swap_fit(cfg, size, "int8", adapter_gb=extra)
    assert counted[0] > omitted[0]


def test_low_host_ram_leaves_weights_pageable(monkeypatch, caplog):
    model = nn.Module()
    model.layers = nn.ModuleList([nn.Linear(4, 4).requires_grad_(False)])
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=GIB))
    monkeypatch.setattr(BlockSwap, "_place_rest", lambda self: None)
    def fail_pin(*args, **kwargs):
        pytest.fail("low RAM must prevent pinning")
    monkeypatch.setattr(torch.Tensor, "pin_memory", fail_pin)
    with SimGPU([("RTX 5060 Ti", 16)]).use(), caplog.at_level("WARNING", logger="rulztrainer"):
        swap = BlockSwap(model, [0], "cuda:0", prefetch=False)
    assert swap.bytes > 0 and swap.pinned_bytes == 0 and not swap.pinned
    assert "not pinning" in caplog.text


def test_fake_oom_drives_per_card_verification_and_recovery():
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
