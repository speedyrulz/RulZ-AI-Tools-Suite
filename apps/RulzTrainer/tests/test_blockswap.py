"""Block swap: a checkpointed tiny DiT gives the same outputs and LoRA gradients with its first blocks' frozen weights
streamed from RAM (CPU here; on a GPU too when one is free, with the side-stream prefetch), the frozen weights stay
in RAM between passes, and the logsnr timestep mode."""
import gc
import sys
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import lora as L  # noqa: E402
from rulztrainer import quant as Q  # noqa: E402
from rulztrainer.blockswap import BlockSwap  # noqa: E402
from rulztrainer.config import TrainConfig  # noqa: E402
from rulztrainer.trainer import sample_sigmas  # noqa: E402


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.ffn = nn.Linear(d, d)

    def forward(self, x):
        return x + self.ffn(torch.relu(self.q(self.norm(x))))


class Tiny(nn.Module):
    def __init__(self, d=64, n=5):
        super().__init__()
        torch.manual_seed(0)
        self.inp = nn.Linear(d, d)
        self.layers = nn.ModuleList(Block(d) for _ in range(n))
        self.requires_grad_(False)

    def forward(self, x):
        x = self.inp(x)
        for b in self.layers:
            x = checkpoint(b, x, use_reentrant=False) if torch.is_grad_enabled() else b(x)
        return x


def _model(device, quantize=False):
    m = Tiny()
    if quantize:
        Q.quantize_module_linears(m.layers, "int8", min_dim=64)
        for mod in m.modules():
            if isinstance(mod, Q.QuantLinear):
                mod.int8_matmul = False
    inj = L.inject_lora(m, 4, 4.0, [], names=[f"layers.{i}.q" for i in range(5)] + ["layers.4.ffn"])
    torch.manual_seed(1)
    for w in inj.values():
        nn.init.normal_(w.lora_up.weight, std=0.02)
    return m, inj


def _run(device, swap, quantize=False):
    m, inj = _model(device, quantize)
    if swap:
        bs = BlockSwap(m, range(3), device)
    else:
        m.to(device)
        bs = None
    x = torch.randn(4, 64, generator=torch.Generator().manual_seed(2)).to(device)
    out = m(x)
    out.pow(2).mean().backward()
    if bs is not None:  # the backward's recomputations stop early: none may leave its GPU copy on the module
        assert len(bs.installed) <= 1, bs.installed
    grads = {n: w.lora_up.weight.grad.detach().cpu().clone() for n, w in inj.items()}
    with torch.no_grad():
        again = m(x).cpu()
    return out.detach().cpu(), grads, again, m, bs, inj


@pytest.mark.parametrize("quantize", [False, True])
def test_same_outputs_and_grads_on_cpu(quantize):
    a = _run("cpu", False, quantize)
    b = _run("cpu", True, quantize)
    assert torch.allclose(a[0], b[0], atol=1e-6) and torch.allclose(a[2], b[2], atol=1e-6)
    for n in a[1]:
        assert torch.allclose(a[1][n], b[1][n], atol=1e-6), n
    # the swapped blocks hold their RAM copies at rest; the rest of the model and the adapters on the device
    bs, inj = b[4], b[5]
    assert bs.bytes > 0 and all(i in bs.entries for i in range(3))
    assert inj["layers.0.q"].lora_up.weight.requires_grad


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_swapping_lowers_the_step_peak_on_gpu():
    """The training step's peak memory with blocks swapped stays below the unswapped one (a recomputation that stops
    early once left every swapped block's GPU copy on its module, so the peak was higher than without swapping)."""
    dev = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
    if torch.cuda.mem_get_info(torch.device(dev))[0] < 2 * 2**30:
        pytest.skip("GPU busy")
    peaks = {}
    for swap in (False, True):
        torch.cuda.empty_cache()
        m, inj = _model(dev, True)
        bs = BlockSwap(m, range(4), dev) if swap else None
        if not swap:
            m.to(dev)
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        x = torch.randn(64, 64, device=dev)
        for _ in range(2):
            m(x).pow(2).mean().backward()
        torch.cuda.synchronize(dev)
        peaks[swap] = torch.cuda.max_memory_allocated(dev)
        del m, inj, bs
    assert peaks[True] < peaks[False]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_same_outputs_and_grads_on_gpu_with_prefetch():
    dev = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
    free, total = torch.cuda.mem_get_info(torch.device(dev))
    if free < 2 * 2**30:
        pytest.skip("GPU busy")
    a = _run(dev, False, True)
    b = _run(dev, True, True)
    assert torch.allclose(a[0], b[0], atol=1e-5) and torch.allclose(a[2], b[2], atol=1e-5)
    for n in a[1]:
        assert torch.allclose(a[1][n], b[1][n], atol=1e-5), n
    m, bs, inj = b[3], b[4], b[5]
    block = m.layers[0]
    assert block.norm.weight.device.type == "cpu" and block.norm.weight.is_pinned()
    assert block.q.base.qdata.device.type == "cpu"  # a quantized Linear's int8 data, in RAM at rest
    assert m.layers[4].q.base.qdata.device.type == "cuda" and inj["layers.0.q"].lora_up.weight.device.type == "cuda"
    # whole-model moves (a sampling model swapped in and out) come back to the same split
    m.to("cpu")
    bs.reoffload()
    assert not bs.installed
    assert m.layers[3].ffn.weight.device.type == "cuda" and m.layers[1].ffn.weight.device.type == "cpu"


STRESS_SLEEP_CYCLES = 5_000_000  # GPU clock cycles each swapped block's start is held back (a few ms)
SENTINEL = 0xA5


def _wide_model(quant, width, blocks):
    """Tiny at `width` with `blocks` blocks: int8 (QuantLinear, int8 data and scales as buffers) or bf16 weights."""
    m = Tiny(width, blocks)
    if quant == "int8":
        Q.quantize_module_linears(m.layers, "int8", min_dim=64)
        for mod in m.modules():
            if isinstance(mod, Q.QuantLinear):
                mod.int8_matmul = False
    elif quant == "bf16":
        m.to(torch.bfloat16)
    else:
        raise ValueError(quant)
    inj = L.inject_lora(m, 4, 4.0, [], names=[f"layers.{i}.q" for i in range(blocks)])
    torch.manual_seed(1)
    for w in inj.values():
        nn.init.normal_(w.lora_up.weight, std=0.02)
    return m, inj


class StressSkipped(Exception):
    """blockswap_stress cannot run its check here (the swapped weights were not all pinned)."""


def _watch_addresses(swap, info, starts):
    """Counts new copies (of 1 MiB or more) that landed at the device address of a copy let go before the GPU had
    even started the pass of the block that used it: starts[i] is an event recorded on the compute stream at the
    start of block i's latest pass (before its hold-back), taken when the copy is let go. Not yet complete when the
    new copy is made, every read of the old weights in that pass is still pending, so a copy that did not wait for
    them would overwrite those weights. Wraps the instance's _copy and _release, so the class's wait methods stay
    patchable."""
    released = {}  # data_ptr -> the start event of the pass that used the copy let go there
    copy, release = swap._copy, swap._release

    def watched_release(i):
        ev = starts.get(i)
        for mod, name, is_buf, _ in swap.entries[i]:
            t = mod._buffers[name] if is_buf else getattr(mod, name)
            if ev is not None and t.is_cuda and t.untyped_storage().nbytes() >= 2 ** 20:
                released[t.data_ptr()] = ev
        release(i)

    def watched_copy(i):
        out = copy(i)
        info["copies"] += 1
        info["reused"] += sum(1 for t in out[0] if t.data_ptr() in released and not released[t.data_ptr()].query())
        return out

    swap._copy, swap._release = watched_copy, watched_release


def blockswap_stress(device, quant="int8", width=2048, tokens=2048, blocks=8, swapped=6, steps=2, reset_mid=False,
                     sleep_cycles=STRESS_SLEEP_CYCLES) -> dict:
    """The block swap stress check (GPU). Each swapped block's start is held back on the GPU (torch.cuda._sleep), so
    the CPU runs blocks ahead and copies are let go while the GPU has not yet run the kernels that read them; weights
    of several MB make the allocator hand their memory to the next copies. Passes when every step's output and the
    LoRA gradients match the unswapped model's within 1e-5, some copy took the address of a copy let go before the GPU
    had even started the pass that read it (_watch_addresses), and (without reset_mid) the peak allocated memory holds
    at most 3 swapped blocks' copies.

    reset_mid: reset() from a hook on the middle swapped block (mid) in every forward, right after the swap's own hook,
    which has just queued the prefetch of block mid + 1 that reset() then drops. Same-size tensors are then allocated
    on the compute stream until one takes a dropped copy's address, and only that one is filled (a sentinel). Each step
    checks the sentinels. The order is forced: a hook right before the swap's hook of block mid queues a sleep of ten
    hold-backs on the side stream, so the dropped copy (queued behind it) cannot start before that sleep ends. The
    compute stream is at most a few hold-backs behind in the forward (the max_inflight limit), so it reaches the
    sentinel's fill well before: without the CPU wait in reset() (_wait_unused) the copy lands after the fill and
    overwrites the sentinel; with it the CPU waits out the sleep and the copy, and only then allocates and fills.

    Raises AssertionError with the reason, StressSkipped when the weights could not all be pinned; returns the counts.
    A script can import it and call it after replacing BlockSwap._wait_after_alloc or BlockSwap._wait_unused with a
    no-op: it must fail then."""
    dt = torch.bfloat16 if quant == "bf16" else torch.float32
    x = torch.randn(tokens, width, generator=torch.Generator().manual_seed(2)).to(device, dt)
    mid = swapped // 2

    def run(swap_on):
        m, inj = _wide_model(quant, width, blocks)
        info = {"copies": 0, "reused": 0, "ready_at_reset": [], "sentinel_hits": 0, "sentinels": 0}
        state = {"forward": False}
        sentinels = []
        starts = {}  # swapped block -> an event at the start of its latest pass (_watch_addresses)
        swap = None
        if swap_on:
            def hold_back(mod, args):
                with torch.cuda.device(device):  # (_sleep runs on the current device)
                    ev = torch.cuda.Event()
                    ev.record(torch.cuda.current_stream(device))
                    starts[mod._rz_swap_index] = ev
                    torch.cuda._sleep(sleep_cycles)

            def delay_side(mod, args):
                if state["forward"]:  # the prefetch the swap's hook queues next waits behind this on the side stream
                    with torch.cuda.stream(swap.stream):
                        torch.cuda._sleep(10 * sleep_cycles)

            for i in range(swapped):  # registered first: the sleep is queued before the swap's own hook's work
                m.layers[i].register_forward_pre_hook(hold_back)
            if reset_mid:
                m.layers[mid].register_forward_pre_hook(delay_side)
            swap = BlockSwap(m, range(swapped), device)
            if swap.pinned_blocks != set(range(swapped)):
                raise StressSkipped("the stress check needs every swapped weight pinned (not enough free RAM?)")
            _watch_addresses(swap, info, starts)
            if reset_mid:
                def reset_hook(mod, args):
                    if not state["forward"]:  # (not in the backward's recomputation)
                        return
                    dropped = {t.data_ptr(): t.untyped_storage().nbytes()
                               for tensors, _, _ in swap.ready.values() for t in tensors}
                    info["ready_at_reset"].append(len(dropped))
                    swap.reset()
                    for ptr, nbytes in dropped.items():
                        if nbytes < 2 ** 20:  # small tensors share the allocator's small pool: not tracked
                            continue
                        held = []  # same-size blocks the allocator hands out first, until the dropped one
                        for _ in range(64):
                            s = torch.empty(nbytes, dtype=torch.uint8, device=device)
                            if s.data_ptr() == ptr:  # filled alone: the first compute kernel on that memory
                                sentinels.append(s.fill_(SENTINEL))
                                info["sentinel_hits"] += 1
                                break
                            held.append(s)
                        held = None

                m.layers[mid].register_forward_pre_hook(reset_hook)
        else:
            m.to(device)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        outs = []
        for _ in range(steps):
            state["forward"] = True
            out = m(x)
            state["forward"] = False
            out.float().pow(2).mean().backward()
            outs.append(out.detach().float().cpu())
            torch.cuda.synchronize(device)
            bad = sum(not bool((s == SENTINEL).all()) for s in sentinels)
            assert not bad, f"{bad} of {len(sentinels)} sentinels overwritten: a dropped copy was still copying in"
            info["sentinels"] += len(sentinels)
            sentinels.clear()
        torch.cuda.synchronize(device)
        info["peak"] = torch.cuda.max_memory_allocated(device)
        if swap is not None:
            info["block_bytes"] = swap.bytes / swapped
        grads = {n: w.lora_up.weight.grad.detach().float().cpu() for n, w in inj.items()}
        m = inj = swap = None
        gc.collect()  # (the hooks make reference cycles: the next run's peak must not hold this model)
        torch.cuda.empty_cache()
        return outs, grads, info

    ref_outs, ref_grads, ref = run(False)
    outs, grads, info = run(True)
    for k, (a, b) in enumerate(zip(ref_outs, outs)):
        assert torch.allclose(a, b, atol=1e-5), f"step {k + 1}: output differs by {float((a - b).abs().max()):.3g}"
    for n in ref_grads:
        assert torch.allclose(ref_grads[n], grads[n], atol=1e-5), \
            f"{n}: gradient differs by {float((ref_grads[n] - grads[n]).abs().max()):.3g}"
    assert info["reused"] > 0, \
        f"no copy took the address of a copy the GPU was still behind on ({info['copies']} copies): not exercised"
    if reset_mid:
        assert info["ready_at_reset"] and all(info["ready_at_reset"]), \
            f"reset found no prefetched copy to drop {info['ready_at_reset']}: not exercised"
        assert info["sentinel_hits"] > 0, "no sentinel took a dropped copy's address: not exercised"
    else:
        limit = ref["peak"] - (swapped - 3) * info["block_bytes"]
        assert info["peak"] <= limit, \
            f"peak {info['peak'] / 2**20:.0f} MiB with swapping, more than 3 blocks' copies (limit {limit / 2**20:.0f})"
    info["ref_peak"] = ref["peak"]
    return info


def _stress_device(min_free_gb=4):
    dev = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
    if torch.cuda.mem_get_info(torch.device(dev))[0] < min_free_gb * 2**30:
        pytest.skip("GPU busy")
    return dev


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
@pytest.mark.parametrize("reset_mid", [False, True])
@pytest.mark.parametrize("quant", ["int8", "bf16"])
def test_block_swap_stress_on_gpu(quant, reset_mid):
    """Copies whose memory is reused while the CPU runs ahead of a held-back GPU still give the unswapped outputs and
    gradients (blockswap_stress). Breaking either wait (BlockSwap._wait_after_alloc, BlockSwap._wait_unused) is meant
    to fail it: to be shown on a GPU by patching each to a no-op."""
    try:
        blockswap_stress(_stress_device(), quant=quant, reset_mid=reset_mid)
    except StressSkipped as e:
        pytest.skip(str(e))


def test_block_swap_validation():
    TrainConfig(block_swap=4).validate()
    for bad, msg in ((dict(block_swap=4, multi_gpu="model_split"), "one GPU"),
                     (dict(block_swap=4, gradient_checkpointing=False), "gradient_checkpointing"),
                     (dict(block_swap=4, finetune=True, learning_rate=1e-5), "fine-tune"),
                     (dict(block_swap=-1), "number of blocks")):
        with pytest.raises(ValueError, match=msg):
            TrainConfig(**bad).validate()


def test_logsnr_timesteps():
    cfg = TrainConfig(timestep_sampling="logsnr", logsnr_mean=-6.0, logsnr_std=2.0)
    s = sample_sigmas(cfg, 20000, torch.Generator().manual_seed(0))
    # log-SNR = 2 log((1 - s) / s) ~ N(-6, 2): the median noise level is sigmoid(3) ~ 0.95
    assert float(s.median()) == pytest.approx(torch.sigmoid(torch.tensor(3.0)).item(), abs=0.01)
    logsnr = 2 * torch.log((1 - s.clamp(max=0.999)) / s)
    assert float(logsnr[s < 0.999].std()) == pytest.approx(2.0, abs=0.25)
    assert float((s < 0.5).float().mean()) < 0.08  # mostly noisy steps
    with pytest.raises(ValueError, match="logsnr_std"):
        TrainConfig(timestep_sampling="logsnr", logsnr_std=0).validate()


class _Mem:
    def __init__(self, available):
        self.available = available


def _pin_setup(monkeypatch, available, fail_on=None, device="cuda:0", slab_bytes=None, headroom=None):
    """A BlockSwap built on CPU tensors with a fake 'cuda' device: the pinned slabs are ordinary CPU memory, counted by
    size (and the fail_on-th raises), no GPU used."""
    import psutil

    from rulztrainer import blockswap as BS

    calls = []

    def fake_slab(nbytes):
        calls.append(nbytes)
        if fail_on is not None and len(calls) == fail_on:
            raise RuntimeError("cudaHostAlloc failed: out of memory")
        return torch.empty(nbytes, dtype=torch.uint8)

    monkeypatch.setattr(BS, "_pinned_empty", fake_slab)
    if slab_bytes is not None:
        monkeypatch.setattr(BS, "SLAB_BYTES", slab_bytes)
    if headroom is not None:
        monkeypatch.setattr(BS, "PIN_HEADROOM_GB", headroom)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: _Mem(available))
    monkeypatch.setattr(BlockSwap, "_place_rest", lambda self: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    m = Tiny()
    bs = BlockSwap(m, range(3), device, prefetch=False)
    return bs, calls


def _swapped_rows(bs):
    return [cpu for rows in bs.entries.values() for _, _, _, cpu in rows]


def _slab_ptrs(bs):
    return {slab.untyped_storage().data_ptr() for slab in bs.slabs}


def test_pins_when_plenty_of_ram(monkeypatch):
    # Every swapped weight ends up in a pinned slab, unchanged; the slabs are powers of two (the pinned allocator
    # rounds nothing) and their sizes are what locked_bytes reports.
    bs, calls = _pin_setup(monkeypatch, 64 * 2**30)
    rows = _swapped_rows(bs)
    assert calls and all(n & (n - 1) == 0 for n in calls) and bs.locked_bytes == sum(calls) >= bs.bytes
    assert len(rows) == 18 and all(cpu.untyped_storage().data_ptr() in _slab_ptrs(bs) for cpu in rows)
    assert bs.pinned and bs.pinned_bytes == bs.bytes > 0 and bs.pinned_blocks == {0, 1, 2}
    ref = Tiny()
    for i in range(3):
        for (_, name, _, cpu), (rname, want) in zip(bs.entries[i], ref.layers[i].named_parameters()):
            assert torch.equal(cpu, want), (i, rname)


def test_does_not_pin_when_ram_is_short(monkeypatch, caplog):
    with caplog.at_level("WARNING", logger="rulztrainer"):
        bs, calls = _pin_setup(monkeypatch, 2**30)  # 1 GB free < the 4 GB headroom
    assert calls == [] and not bs.pinned and bs.pinned_bytes == 0 and bs.bytes > 0
    assert len([r for r in caplog.records if "not pinning" in r.getMessage()]) == 1


@pytest.mark.parametrize("cpu, available, pins", [
    ((0, 0), 1.3e9, False),  # weights on the GPU: both slabs are new RAM (2.15 GB), not the 1.2 GB of weights
    ((0, 0), 2.2e9, True),
    ((1.0e9, 0.2e9), 1.3e9, True),  # weights in RAM: the first slab's are let go before the second is taken
])
def test_the_ram_check_counts_the_slabs_not_the_weights(monkeypatch, cpu, available, pins):
    # Two 1 GiB slabs for 1.2 GB of weights. Breaking it (the weights' bytes counted, as before the slabs, or the
    # weights already in RAM never let go) flips the first or the last case.
    import psutil

    from rulztrainer import blockswap as BS

    monkeypatch.setattr(BS, "PIN_HEADROOM_GB", 0)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: _Mem(available))
    plan = {"sizes": [2**30, 2**30], "cpu": list(cpu), "data": int(1.2e9)}
    assert BlockSwap._enough_ram_to_pin(None, plan) is pins


def test_pin_failure_keeps_the_rest_pageable(monkeypatch, caplog):
    # 32 KiB slabs: block 0's two Linear weights fill the first, its four small tensors and block 1's first weight
    # go in the second, the third fails. Block 0 is pinned, the rest stays in ordinary RAM, no slab is asked for
    # after the failure.
    with caplog.at_level("WARNING", logger="rulztrainer"):
        bs, calls = _pin_setup(monkeypatch, 64 * 2**30, fail_on=3, slab_bytes=32768)
    assert len(calls) == 3  # it stopped trying after the failure
    assert not bs.pinned and 0 < bs.pinned_bytes < bs.bytes and bs.pinned_blocks == {0}
    assert len(_swapped_rows(bs)) == 18 and bs.bytes > 0
    assert len([r for r in caplog.records if "pinning failed" in r.getMessage()]) == 1
    ref = Tiny()
    for i in range(3):  # pinned or not, every weight is the model's own
        for (_, _, _, cpu), want in zip(bs.entries[i], ref.layers[i].parameters()):
            assert torch.equal(cpu, want)


def test_plan_slabs_packs_h3_blocks_far_tighter_than_one_pin_per_tensor():
    # MiniMax H3's int8 block: qkv, out, fc1, fc2 (385 MB) and six small norm vectors. Pinned one by one, the
    # allocator rounds each up to a power of two: +57%. In slabs, 30 blocks take under 4% more than their weights.
    # Every slab is a power of two, no tensor crosses a slab's end or another tensor, and offsets are aligned.
    from rulztrainer.blockswap import SLAB_ALIGN, _pow2_ceil, plan_slabs

    block = [154_140_672, 115_605_504, 77_070_336, 38_535_168] + [21_504] * 6
    sizes = block * 30
    slabs, where = plan_slabs(sizes)
    data = sum(sizes)
    assert sum(_pow2_ceil(n) for n in sizes) / data > 1.56
    assert sum(slabs) / data < 1.04
    assert all(n & (n - 1) == 0 and n <= 2**30 for n in slabs)
    spans: dict[int, list] = {}
    for n, (k, off) in zip(sizes, where):
        assert off % SLAB_ALIGN == 0 and off + n <= slabs[k]
        spans.setdefault(k, []).append((off, off + n))
    for parts in spans.values():
        parts.sort()
        assert all(a[1] <= b[0] for a, b in zip(parts, parts[1:]))


def test_layout_keeps_dense_strides_and_makes_others_contiguous():
    from rulztrainer.blockswap import _layout

    assert _layout(torch.zeros(3, 5).t()) == ((5, 3), (1, 5), 60)  # transposed: dense, kept
    assert _layout(torch.zeros(4).expand(3, 4)) == ((3, 4), (4, 1), 48)  # overlapping: contiguous
    assert _layout(torch.zeros(4, 6)[:, ::2]) == ((4, 3), (3, 1), 48)  # gaps: contiguous


def test_no_pin_without_cuda(monkeypatch):
    bs, calls = _pin_setup(monkeypatch, 64 * 2**30, device="cpu")
    assert not bs.cuda and calls == [] and not bs.pinned


def test_the_block_prefetched_next_follows_the_pass_turning_round():
    """A forward runs the swapped blocks up, its recomputation runs them down: the turn (the last block twice) and a
    new forward after a recomputation that stopped above block 0 prefetch the block that really comes next."""
    from rulztrainer.blockswap import BlockSwap

    bs = BlockSwap.__new__(BlockSwap)
    bs.indices, bs.last, bs.down = [0, 1, 2, 3], None, False

    def run(order):
        out = []
        for i in order:
            out.append(bs._next(i))
            bs.last = i
        return out

    assert run([0, 1, 2, 3]) == [1, 2, 3, None]
    assert run([3, 2, 1, 0]) == [2, 1, 0, None]  # the turn: block 2 is fetched while block 3 recomputes
    assert run([0, 1, 2, 3]) == [1, 2, 3, None]  # the next forward
    assert run([3, 2]) == [2, 1]  # a recomputation that stops at block 2 (blocks 0 and 1 kept their activations)
    assert run([0]) == [1]  # the next forward starts at block 0: up, not down
    run([1, 2, 3])
    assert run([1]) == [0]  # a recomputation starting below the late blocks that kept their activations
