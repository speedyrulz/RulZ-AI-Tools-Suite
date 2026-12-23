"""RulZ code that reads a fake torch.cuda (tests/simgpu.py), after Fizgig (Apache 2.0).

Every test names what breaking its target would look like. Not driven here: trainer.py's verify_round is a closure
inside the Trainer's calibration method (it needs the model, step_once, keep_counts, free_cuda ...), so the OOM test
below drives the real checkpointing.verify_kept_counts / verify_outcomes with a runner that mirrors verify_round's
accounting instead.
"""
import logging
import sys
from types import SimpleNamespace

import psutil
import pytest
import torch
from torch import nn

from simgpu import GIB, SimGPU
from rulztrainer import blockswap, checkpointing, measured, multigpu, oom_recovery, renderhelper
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
    # Breaking it (ignoring free RAM) asks for a pinned slab, which fails this test.
    _pin_env(monkeypatch, GIB)
    monkeypatch.setattr(blockswap, "_pinned_empty", lambda n: pytest.fail("low RAM must prevent pinning"))
    with SimGPU([("RTX 5060 Ti", 16)]).use(), caplog.at_level("WARNING", logger="rulztrainer"):
        swap = BlockSwap(_swap_model(), [0, 1], "cuda:0", prefetch=False)
    assert swap.bytes == 160 and swap.pinned_bytes == 0 and not swap.pinned
    assert "not pinning" in caplog.text


def test_plenty_of_ram_pins_every_swapped_weight_and_makes_the_stream_on_its_card(monkeypatch):
    # With 64 GiB available all four tensors (2 blocks x weight+bias) are pinned, in one slab (4 KiB: four tensors
    # at 1 KiB offsets). The prefetch stream is created on the swap's own card. Breaking it: pinned_bytes short of
    # bytes, or a stream made on card 0 / none.
    _pin_env(monkeypatch, 64 * GIB)
    pinned = []
    monkeypatch.setattr(blockswap, "_pinned_empty",
                        lambda n: pinned.append(n) or torch.empty(n, dtype=torch.uint8))
    with SimGPU([("RTX 5060 Ti", 16), ("RTX 5090", 32)]).use():
        swap = BlockSwap(_swap_model(), [0, 1], "cuda:1", prefetch=True)
    assert pinned == [4096] and swap.pinned and swap.pinned_bytes == swap.bytes == 160 and swap.locked_bytes == 4096
    assert swap.stream is not None and swap.stream.device == torch.device("cuda:1")


def test_pin_failure_falls_back_to_pageable_for_the_rest(monkeypatch, caplog):
    # The pin_failed RuntimeError fallback: with 1 KiB slabs each tensor has its own, and the second slab fails, so
    # only the first weight (64 bytes) counts as pinned, no slab is asked for after the failure, every weight still
    # ends up in swap.bytes, pinned is False and a warning is logged. Breaking it: the RuntimeError escapes, slabs
    # are asked for again for later tensors (calls != 2), or pinned wrongly reads True.
    _pin_env(monkeypatch, 64 * GIB)
    monkeypatch.setattr(blockswap, "SLAB_BYTES", 1024)
    calls = []

    def flaky(n):
        calls.append(n)
        if len(calls) > 1:
            raise RuntimeError("CUDA error: out of memory (pinned)")
        return torch.empty(n, dtype=torch.uint8)

    monkeypatch.setattr(blockswap, "_pinned_empty", flaky)
    with SimGPU([("RTX 5060 Ti", 16)]).use(), caplog.at_level("WARNING", logger="rulztrainer"):
        swap = BlockSwap(_swap_model(), [0, 1], "cuda:0", prefetch=False)
    assert len(calls) == 2
    assert swap.pinned_bytes == 64 and swap.bytes == 160 and not swap.pinned
    assert "pinning failed" in caplog.text


class _Chain(nn.Module):
    """Checkpointed blocks of LayerNorm + Linear (4 frozen tensors each) behind a trainable head."""

    def __init__(self, n=4, d=8):
        super().__init__()
        torch.manual_seed(0)
        self.layers = nn.ModuleList(nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d)) for _ in range(n))
        self.requires_grad_(False)
        self.head = nn.Linear(d, d)

    def forward(self, x):
        from torch.utils.checkpoint import checkpoint

        for b in self.layers:
            x = checkpoint(b, x, use_reentrant=False) if torch.is_grad_enabled() else b(x)
        return self.head(x)


def _chain_step(m):
    """Forward and backward (the backward recomputes every checkpointed block): output and input gradient."""
    x = torch.randn(3, 8, generator=torch.Generator().manual_seed(2)).requires_grad_(True)
    out = m(x)
    out.pow(2).mean().backward()
    return out.detach(), x.grad.detach()


def _stream_env(monkeypatch, sim, pin_fail_on=None, oom_on=None, copy_fail_on=None):
    """BlockSwap's CUDA work on CPU tensors under the fake: allocations on a 'cuda' device (empty_like, .to) give CPU
    tensors, and they, the asynchronous copies and record_stream go into sim.log with the stream current at the
    time: ("alloc", stream, tensor), ("copy", stream, destination), ("record_stream", stream, tensor). A pinned slab
    is ordinary CPU memory, one per block (4 KiB slabs: a block's four tensors at 1 KiB offsets), and the
    pin_fail_on-th fails; empty_like fails on call oom_on, an asynchronous copy_ on call copy_fail_on."""
    _pin_env(monkeypatch, 64 * GIB)
    monkeypatch.setattr(blockswap, "SLAB_BYTES", 4096)
    pins, allocs, copies = [], [], []

    def fake_pin(nbytes):
        pins.append(1)
        if pin_fail_on is not None and len(pins) == pin_fail_on:
            raise RuntimeError("cudaHostAlloc failed: out of memory")
        return torch.empty(nbytes, dtype=torch.uint8)

    real_empty_like, real_to, real_copy = torch.empty_like, torch.Tensor.to, torch.Tensor.copy_

    def fake_empty_like(t, *a, device=None, **k):
        allocs.append(1)
        if oom_on is not None and len(allocs) == oom_on:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (simulated)")
        out = real_empty_like(t, *a, **k)
        sim.log.append(("alloc", torch.cuda.current_stream(device), out))
        return out

    def fake_to(self, *a, **k):
        dev = a[0] if a else k.get("device")
        if isinstance(dev, (str, torch.device)) and torch.device(dev).type == "cuda":
            out = self.clone()
            sim.log.append(("alloc", torch.cuda.current_stream(dev), out))
            sim.log.append(("copy", torch.cuda.current_stream(dev), out))
            return out
        return real_to(self, *a, **k)

    def fake_copy(self, src, non_blocking=False):
        if non_blocking:
            copies.append(1)
            if copy_fail_on is not None and len(copies) == copy_fail_on:
                raise RuntimeError("CUDA error: an illegal memory access was encountered (simulated)")
            sim.log.append(("copy", torch.cuda.current_stream(), self))
        return real_copy(self, src, non_blocking)

    monkeypatch.setattr(blockswap, "_pinned_empty", fake_pin)
    monkeypatch.setattr(torch, "empty_like", fake_empty_like)
    monkeypatch.setattr(torch.Tensor, "to", fake_to)
    monkeypatch.setattr(torch.Tensor, "copy_", fake_copy)
    monkeypatch.setattr(torch.Tensor, "record_stream",
                        lambda self, stream: sim.log.append(("record_stream", stream, self)))


def _entries(log, kind):
    return [(n, e) for n, e in enumerate(log) if e[0] == kind]


def _check_pinned_copy_order(sim, swap):
    """Every asynchronous copy into a compute-stream allocation is ordered after that allocation: the allocation, then
    an event recorded on the compute stream, then the side stream waiting for it, then the copy. Breaking it (the
    allocation on the side stream, the event recorded before the allocation, no wait) fails one of the asserts."""
    log, compute = sim.log, sim.default_streams[0]
    allocated = {id(e[2]): n for n, e in _entries(log, "alloc") if e[1] is compute}
    copies = [(n, e) for n, e in _entries(log, "copy") if id(e[2]) in allocated]
    assert copies
    for n, (_, stream, dst) in copies:
        assert stream is swap.stream
        a = allocated[id(dst)]
        waits = [w for w, e in _entries(log, "wait_event") if e[1] is swap.stream and a < w < n]
        assert waits, "a copy into a new allocation without the side stream waiting first"
        event = log[waits[-1]][2]
        assert any(e[1] is event and e[2] is compute and a < r < waits[-1] for r, e in _entries(log, "record")), \
            "the side stream waited for an event recorded before the allocation, or not on the compute stream"


def test_pinned_copies_take_the_compute_streams_memory_and_need_no_record_stream(monkeypatch):
    # The fix for released copies held back by record_stream (rental 2026-12-17): with every weight pinned, each copy
    # is allocated while the compute stream is current, filled on the side stream after waiting for that allocation,
    # waited for by the compute stream before use, and never tagged with record_stream. Same outputs and gradients as
    # without swapping. Breaking it: an allocation on the side stream, a record_stream call, a copy that does not
    # wait, or a block used without the compute stream waiting for its copy.
    ref = _chain_step(_Chain())
    sim = SimGPU([("RTX 5090", 32)])
    _stream_env(monkeypatch, sim)
    with sim.use():
        m = _Chain()
        swap = BlockSwap(m, [0, 1, 2], "cuda:0")
        assert swap.pinned and swap.pinned_blocks == {0, 1, 2}
        out, grad = _chain_step(m)
    assert torch.allclose(out, ref[0]) and torch.allclose(grad, ref[1])
    compute = sim.default_streams[0]
    allocs = _entries(sim.log, "alloc")
    assert len(allocs) == 2 * 3 * 4  # three blocks of four tensors, in the forward and again in the recomputation
    assert all(e[1] is compute for _, e in allocs)
    assert not _entries(sim.log, "record_stream")
    _check_pinned_copy_order(sim, swap)
    # every copy-done event recorded on the side stream is waited for by the compute stream (each copy was used)
    done = [e[1] for _, e in _entries(sim.log, "record") if e[2] is swap.stream]
    waited = {id(e[2]) for _, e in _entries(sim.log, "wait_event") if e[1] is compute}
    assert len(done) == 6 and all(id(ev) in waited for ev in done)
    assert not swap.ready


@pytest.mark.parametrize("pin_fail_on, pinned", [(None, set()), (2, {0})])
def test_blocks_in_pageable_ram_keep_the_side_stream_path(monkeypatch, pin_fail_on, pinned):
    # pin=False, or pinning that fails at block 1's slab (block 0 pinned, blocks 1 and 2 not): a
    # block with any pageable weight is copied as before the fix, allocated on the side stream and tagged with
    # record_stream for the compute stream where it is used (a copy from pageable RAM holds the CPU, so waiting for
    # the compute stream as well would idle the GPU). A fully pinned block takes the new path. Breaking it: the path
    # picked for the whole swap, or a block judged pinned when its pinning failed partway.
    ref = _chain_step(_Chain())
    sim = SimGPU([("RTX 5090", 32)])
    _stream_env(monkeypatch, sim, pin_fail_on=pin_fail_on)
    with sim.use():
        m = _Chain()
        swap = BlockSwap(m, [0, 1, 2], "cuda:0", pin=pin_fail_on is not None)
        assert swap.pinned_blocks == pinned and not swap.pinned
        out, grad = _chain_step(m)
    assert torch.allclose(out, ref[0]) and torch.allclose(grad, ref[1])
    compute = sim.default_streams[0]
    allocs = _entries(sim.log, "alloc")
    on_side = [e[2] for _, e in allocs if e[1] is swap.stream]
    on_compute = [e[2] for _, e in allocs if e[1] is compute]
    assert len(on_side) == 2 * 4 * (3 - len(pinned)) and len(on_compute) == 2 * 4 * len(pinned)
    tagged = {id(e[2]) for _, e in _entries(sim.log, "record_stream") if e[1] is compute}
    assert {id(t) for t in on_side} == tagged
    if pinned:
        _check_pinned_copy_order(sim, swap)


@pytest.mark.parametrize("path", ["reset", "remove", "set_extras_enabled"])
def test_unused_prefetched_copies_are_waited_for_before_they_go(monkeypatch, path):
    # A prefetched copy dropped unused (reset from the OOM handler or set_extras_enabled, remove) goes back to the
    # compute stream's pool at once, while the side stream may still be writing into it; and set_extras_enabled then
    # writes norm offsets into the pinned weights a queued copy may still read. So the CPU waits for the whole side
    # stream first, while ready still holds the copy and before any weight is written. Breaking it (_wait_unused a
    # no-op, ready cleared first, a stream wait instead of the CPU one, a path that skips the wait, the offsets written
    # before the wait) fails the asserts.
    from rulztrainer import lora as L
    from simgpu import SimStream

    sim = SimGPU([("RTX 5090", 32)])
    _stream_env(monkeypatch, sim)
    m = _Chain()
    waits = []
    real_sync = SimStream.synchronize
    with sim.use():
        swap = BlockSwap(m, [0, 1, 2], "cuda:0")
        m._rz_block_swap = swap
        norm = m.layers[2][0].weight  # block 2 at rest: its parameter is the pinned RAM copy the side stream reads
        assert norm.data_ptr() == swap.entries[2][0][3].data_ptr()
        m._rz_param_diffs = [(norm, torch.full_like(norm, 5.0), torch.zeros_like(norm))]  # a sampling LoRA's offset
        swap._pre(m.layers[0], (torch.zeros(1, 8),))  # block 0 runs; block 1 is prefetched and not used yet
        assert list(swap.ready) == [1]

        def sync(stream):
            waits.append((stream, 1 in swap.ready, bool((norm == 5.0).all())))
            return real_sync(stream)

        monkeypatch.setattr(SimStream, "synchronize", sync)
        if path == "reset":
            swap.reset()
        elif path == "remove":
            swap.remove()
            assert not swap.hooks
        else:
            L.set_extras_enabled(m, False)
            assert bool((norm == 5.0).all())  # (the offset really was written, after the wait)
    assert (swap.stream, True, False) in waits and not swap.ready


def test_an_allocation_failure_mid_block_queues_no_copy(monkeypatch):
    # Block 0 runs (four allocations, copied), then the prefetch of block 1 runs out of memory on its second tensor.
    # All of a block's tensors are allocated before anything is queued, so nothing of block 1 was queued that could
    # still write into the memory being given back, and ready does not hold it. Breaking it (allocating and copying
    # tensor by tensor) puts block 1's first copy or a side-stream wait in the log.
    sim = SimGPU([("RTX 5090", 32)])
    _stream_env(monkeypatch, sim, oom_on=6)
    m = _Chain()
    with sim.use():
        swap = BlockSwap(m, [0, 1, 2], "cuda:0")
        with pytest.raises(torch.cuda.OutOfMemoryError):
            swap._pre(m.layers[0], (torch.zeros(1, 8),))
    assert len(_entries(sim.log, "alloc")) == 5
    assert len(_entries(sim.log, "copy")) == 4  # block 0's four tensors only
    assert len([e for _, e in _entries(sim.log, "wait_event") if e[1] is swap.stream]) == 1
    assert len([e for _, e in _entries(sim.log, "record") if e[2] is swap.stream]) == 1
    assert not swap.ready and swap.installed == {0}


def test_an_error_while_queueing_copies_waits_for_the_side_stream(monkeypatch):
    # An error after some of a block's copies were queued: the side stream is synchronized before the error goes on,
    # so the copies already queued have landed before their memory can go back to the pool. Breaking it (no
    # synchronize) leaves no stream_synchronize in the log.
    sim = SimGPU([("RTX 5090", 32)])
    _stream_env(monkeypatch, sim, copy_fail_on=2)
    m = _Chain()
    with sim.use():
        swap = BlockSwap(m, [0, 1, 2], "cuda:0")
        with pytest.raises(RuntimeError, match="illegal memory access"):
            swap._copy(0)
    assert [e for _, e in _entries(sim.log, "stream_synchronize")] == [("stream_synchronize", swap.stream)]


def test_a_failing_wait_after_a_copy_error_keeps_the_copy_error(monkeypatch, caplog):
    # After a CUDA error the side stream's synchronize can fail too: the copy's own error is the one raised, and the
    # failed wait is logged. Breaking it (a bare synchronize) raises the synchronize's error instead.
    sim = SimGPU([("RTX 5090", 32)])
    _stream_env(monkeypatch, sim, copy_fail_on=2)
    m = _Chain()
    with sim.use():
        swap = BlockSwap(m, [0, 1, 2], "cuda:0")

        def sync_fails():
            raise RuntimeError("CUDA error: unspecified launch failure")

        monkeypatch.setattr(swap.stream, "synchronize", sync_fails)
        with caplog.at_level(logging.WARNING, logger="rulztrainer"), \
                pytest.raises(RuntimeError, match="illegal memory access"):
            swap._copy(0)
    assert "failed too" in caplog.text


def test_a_copy_used_on_another_stream_is_tagged_for_it(monkeypatch):
    # A prefetched copy took the memory of the stream current when it was made; used while another stream is current
    # it is tagged with record_stream for that one, so its memory waits for that stream too. The trainer runs every
    # pass on one stream, so this only guards a future change. Breaking it: no record_stream for the other stream.
    sim = SimGPU([("RTX 5090", 32)])
    _stream_env(monkeypatch, sim)
    m = _Chain()
    with sim.use():
        swap = BlockSwap(m, [0, 1, 2], "cuda:0")
        swap._pre(m.layers[0], (torch.zeros(1, 8),))
        assert not _entries(sim.log, "record_stream")
        other = torch.cuda.Stream(torch.device("cuda:0"))
        with torch.cuda.stream(other):
            swap._pre(m.layers[1], (torch.zeros(1, 8),))
    tagged = [e for _, e in _entries(sim.log, "record_stream")]
    assert len(tagged) == 4 and all(e[1] is other for e in tagged)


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
