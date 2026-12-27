"""Activation offloading's RAM (rulztrainer.actoffload), on the CPU: a stand-in for torch's page-locked allocator, and
side streams that run nothing before something waits for them. Page-locked RAM was taken one tensor at a time, which
the allocator rounds up to a power of two each, with no look at the free RAM, and a failure ended the run."""
import gc
import random
import sys
import threading
from contextlib import contextmanager
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rulztrainer import actoffload, blockswap  # noqa: E402
from rulztrainer import oom_recovery as R  # noqa: E402
from rulztrainer.actoffload import ActivationOffload  # noqa: E402
from rulztrainer.checkpointing import checkpointed, compile_save_attention, set_kept_blocks  # noqa: E402

KIB, GIB = 1 << 10, 1 << 30
_empty = torch.empty


# ------------------------------------------------------------------ stand-ins
class Pins:
    """torch.empty(pin_memory=True) as torch's page-locked allocator does it: every request takes the power of two
    above it. `limit`: how many bytes there are to lock."""

    def __init__(self):
        self.locked, self.limit, self.asked = 0, None, []
        self.used_by = []  # the stream of every copy into and out of RAM

    def empty(self, *size, pin_memory=False, **kw):
        t = _empty(*size, **kw)
        if pin_memory:
            n = t.numel() * t.element_size()
            self.asked.append(n)
            took = 1 << (n - 1).bit_length()
            if self.limit is not None and self.locked + took > self.limit:
                raise RuntimeError("CUDA error: out of memory")
            self.locked += took
        return t


class LazyStream:
    """A side stream that runs its queue only when something waits for one of its events: the latest a GPU could."""

    def __init__(self, device=None):
        self.queue = []

    def wait_event(self, event):
        self.queue.append(event.wait_for)

    def run_until(self, mark):
        while self.queue:
            op = self.queue.pop(0)
            if op is mark:
                return
            op()


class LazyEvent:
    def __init__(self):
        self.stream = None

    def record(self, stream):
        self.stream = stream
        if isinstance(stream, LazyStream):
            stream.queue.append(self.mark)

    def mark(self):
        pass

    def wait_for(self):
        if isinstance(self.stream, LazyStream) and any(op == self.mark for op in self.stream.queue):
            self.stream.run_until(next(op for op in self.stream.queue if op == self.mark))

    synchronize = wait_for


class MainStream:
    """The compute stream: runs at once, and a wait on it is a wait now."""

    def wait_event(self, event):
        event.wait_for()


@pytest.fixture
def card(monkeypatch):
    """CPU tensors that pass for CUDA ones, copies on side streams run as late as they can, and plenty of free RAM.
    Yields the page-locked allocator's stand-in; `ram` is what psutil says is free."""
    import psutil

    pins, here = Pins(), threading.local()
    pins.ram = 512 * GIB
    copy_, to, full_like = torch.Tensor.copy_, torch.Tensor.to, torch.full_like

    @contextmanager
    def stream(s):
        before, here.side = getattr(here, "side", None), s
        try:
            yield
        finally:
            here.side = before

    def lazy_copy(self, src, non_blocking=False):
        side = getattr(here, "side", None)
        if side is None:
            return copy_(self, src)
        pins.used_by.append(side)
        side.queue.append(lambda: copy_(self, src))
        return self

    def lazy_to(self, *args, **kw):
        side = getattr(here, "side", None)
        if side is None:
            return to(self, *args, **kw)
        out = full_like(self, float("nan"))  # what the GPU memory holds until the copy has run
        pins.used_by.append(side)
        side.queue.append(lambda: copy_(out, self))
        return out

    monkeypatch.setattr(torch, "empty", pins.empty)
    monkeypatch.setattr(torch, "empty_like", lambda t, device=None: full_like(t, float("nan")))  # (as in lazy_to)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: type("Mem", (), {"available": pins.ram})())
    monkeypatch.setattr(torch.cuda, "Stream", LazyStream)
    monkeypatch.setattr(torch.cuda, "Event", LazyEvent)
    monkeypatch.setattr(torch.cuda, "stream", stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: MainStream())
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda t: True), raising=False)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda t, s: None, raising=False)
    monkeypatch.setattr(torch.Tensor, "copy_", lazy_copy)
    monkeypatch.setattr(torch.Tensor, "to", lazy_to)
    monkeypatch.setattr(blockswap, "SLAB_BYTES", 1024 * KIB)
    return pins


class Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.a, self.b = nn.Linear(dim, dim), nn.Linear(dim, dim)

    def forward(self, x, rope):
        return x + self.b(torch.nn.functional.gelu(self.a(x * rope)))


class Attention(Block):
    """A block with an attention kernel, whose output checkpoint_save_attention keeps."""

    def forward(self, x, rope):
        h = self.a(x * rope)[None, None]
        return x + self.b(torch.nn.functional.scaled_dot_product_attention(h, h, h)[0, 0])


class Stack(nn.Module):
    def __init__(self, n, dim=64, block=Block):
        super().__init__()
        torch.manual_seed(0)
        self.layers = nn.ModuleList(block(dim) for _ in range(n))

    def forward(self, x, rope):
        for block in self.layers:
            x = block(x, rope) if getattr(block, "keep_activations", False) else checkpointed(self, block, x, rope)
        return x


def inputs(kib, dim=64, seed=0):
    """A float32 input of `kib` KiB (what each block saves), and what it is multiplied with (needs no gradient)."""
    gen = torch.Generator().manual_seed(seed)
    rows = kib * KIB // 4 // dim
    return torch.randn(rows, dim, generator=gen).requires_grad_(), torch.randn(rows, dim, generator=gen)


def grads(model, *batches):
    """One step: every batch forward and backward."""
    model.zero_grad(set_to_none=True)
    for x, rope in batches:
        model(x, rope).square().mean().backward()
    return [p.grad.clone() for p in model.parameters()]


def offloaded(model, **kw):
    off = ActivationOffload(min_bytes=KIB, model=model, **kw)
    off.enabled = True
    model.activation_offload = off
    return off


def same(a, b):
    return len(a) == len(b) and all(torch.equal(x, y) for x, y in zip(a, b))


# ------------------------------------------------------------------ what was wrong
def test_the_page_locked_ram_stays_near_the_bytes_that_wait_in_it(card):
    """50 blocks of 129 KiB each: one page-locked tensor per block took 256 KiB each, twice the data."""
    model = Stack(50)
    batch = inputs(129)
    plain = grads(model, batch)
    off = offloaded(model)
    assert same(plain, grads(model, batch))
    data = off.take_bytes()
    assert data == 50 * 129 * KIB
    assert card.locked < 1.2 * data


def test_no_page_locked_memory_left_does_not_end_the_step(card):
    model = Stack(6)
    batch = inputs(129)
    plain = grads(model, batch)
    offloaded(model)
    card.limit = 300 * KIB
    assert same(plain, grads(model, batch))


def test_little_free_ram_is_not_page_locked(card):
    model = Stack(6)
    batch = inputs(129)
    plain = grads(model, batch)
    offloaded(model)
    card.ram = 2 * GIB  # under the headroom block swap keeps free too
    assert same(plain, grads(model, batch))
    assert card.locked == 0


def test_out_of_memory_recovery_turns_the_offload_off_when_pinning_failed(tmp_path):
    """More block swap takes more page-locked RAM, so it cannot help a run that found none left."""
    state = tmp_path / "state_000100"
    state.mkdir()
    (state / "train_state.pt").write_bytes(b"x")
    cfg = {"save_state": True, "save_every": 250, "oom_retries": 3, "gradient_checkpointing": True,
           "checkpoint_keep_blocks": 0, "block_swap": 20, "activation_offload": True}
    status = {"step": 110, "states": [str(state)], "error": "RuntimeError: CUDA error: out of memory"}
    d = R.plan(cfg, status, "gpu", [{"kind": "gpu", "step": 105}], 50)
    assert d["do"] == "continue" and d["lighter"]
    assert d["config"]["activation_offload"] is False and d["config"]["block_swap"] == 20


# ------------------------------------------------------------------ slabs
def test_slabs_never_take_more_than_one_pin_per_tensor_did(card):
    """With the count known, for sizes just above, between and at powers of two, and for tensors bigger than a slab."""
    for kib in (129, 206, 240, 256, 48, 520, 1100, 16):
        for count in (1, 2, 3, 7, 28, 50):
            card.locked = 0
            slabs = actoffload.Slabs(expected=lambda: count)
            kept = [slabs.take(torch.zeros(kib * KIB // 4)) for _ in range(count)]
            rounded = count * blockswap._pow2_ceil(kib * KIB)
            assert slabs.locked_bytes == card.locked <= rounded, (kib, count)
            assert card.locked >= sum(s.cpu.numel() * 4 for s in kept)
            if count == 50:  # at most the eighth a full slab may leave over, and one tensor's rounding at the end
                assert card.locked <= count * kib * KIB * 8 / 7 + 2 * blockswap._pow2_ceil(kib * KIB), kib


def test_places_do_not_overlap_and_keep_shape_and_dtype(card):
    slabs = actoffload.Slabs(expected=lambda: 5)
    shapes = [((3, 700), torch.bfloat16), ((5, 7, 11), torch.float32), ((1,), torch.float64), ((9999,), torch.uint8),
              ((2, 1000), torch.complex64)]
    want = [(torch.rand(shape) * 200).to(dtype) for shape, dtype in shapes]
    kept = [slabs.take(t) for t in want]
    for s, t in zip(kept, want):
        s.cpu.copy_(t)
    for s, t in zip(kept, want):
        assert s.cpu.dtype == t.dtype and s.cpu.shape == t.shape and torch.equal(s.cpu, t)
        assert s.cpu.data_ptr() % t.element_size() == 0


def test_the_slabs_are_used_again_step_after_step(card):
    """Nothing is page-locked after the first step while the steps are alike, with several micro-batches a step too."""
    model = Stack(9)
    steps = [[inputs(129, seed=3 * k + j) for j in range(1 + k % 3)] for k in range(5)]
    plain = [grads(model, *batches) for batches in steps]
    off = offloaded(model)
    asked = None
    for want, batches in zip(plain, steps):
        assert same(want, grads(model, *batches))
        assert asked in (None, len(card.asked))
        asked = len(card.asked)
        assert off.take_bytes() == len(batches) * 9 * 129 * KIB
    assert off.ram_bytes() == (card.locked, 0) and card.locked < 0.7 * 9 * 256 * KIB  # (256: one pin per tensor)


def test_a_later_step_that_needs_more_adds_slabs_and_keeps_the_ones_there(card):
    model = Stack(12)
    small, large = inputs(129), inputs(260, seed=1)
    set_kept_blocks(model, range(8, 12))
    few = grads(model, small)
    set_kept_blocks(model, [])
    more, big = grads(model, small), grads(model, large)
    off = offloaded(model)
    set_kept_blocks(model, range(8, 12))
    assert same(few, grads(model, small))
    first = [s.memory.data_ptr() for s in off.slabs[torch.device("cpu")].slabs]
    set_kept_blocks(model, [])  # as after an out-of-memory step: fewer blocks keep their activations
    assert same(more, grads(model, small)) and same(big, grads(model, large))
    slabs = off.slabs[torch.device("cpu")].slabs
    assert [s.memory.data_ptr() for s in slabs][:len(first)] == first and len(slabs) > len(first)
    held = off.ram_bytes()
    assert same(more, grads(model, small)) and same(big, grads(model, large)) and off.ram_bytes() == held


def test_every_copy_of_a_gpu_runs_on_its_one_side_stream(card):
    """What lets a place be used again while the GPU has not yet run the copy out of it: the copy into it is queued
    behind that one. So a GPU has its own slabs, and all copies of them go through its own stream."""
    model = Stack(5)
    off = offloaded(model)
    grads(model, inputs(129))
    assert len(card.used_by) == 2 * 5 and set(card.used_by) == {off.streams[torch.device("cpu")]}
    a, b = torch.device("cuda:0"), torch.device("cuda:1")
    assert off._slabs(a) is off._slabs(a) and off._slabs(a) is not off._slabs(b)
    assert off._stream(a) is off._stream(a) and off._stream(a) is not off._stream(b)


def test_the_count_a_forward_is_planned_for():
    """The checkpointed blocks from the first trained one on; with a model split those of the GPU."""
    model = Stack(10)
    off = ActivationOffload(model=model)
    cpu, gpu = torch.device("cpu"), torch.device("cuda:1")
    assert off._expected(cpu) == 10
    for block in model.layers[:4]:
        block.requires_grad_(False)
    set_kept_blocks(model, [8, 9])
    assert off._expected(cpu) == 4
    model.split_assignment = ["cuda:0"] * 5 + ["cuda:1"] * 5
    assert off._expected(torch.device("cuda:0")) == 1 and off._expected(gpu) == 3
    assert ActivationOffload()._expected(cpu) == 0  # no model given: as many again as are waiting


# ------------------------------------------------------------------ what is saved stays until autograd is done with it
def test_a_graph_still_waiting_keeps_its_inputs_through_other_steps(card):
    """Two forwards before any backward (a second prediction, or a graph an error left behind while the step is trained
    again): the later passes may not write over what the first one saved."""
    model = Stack(7)
    first, second = inputs(129, seed=1), inputs(129, seed=2)
    plain_first, plain_second = grads(model, first), grads(model, second)
    off = offloaded(model)
    model.zero_grad(set_to_none=True)
    waiting = model(*first).square().mean()
    kept = [p.clone() for p in grads(model, second)]
    assert same(plain_second, kept) and same(plain_second, grads(model, second))
    model.zero_grad(set_to_none=True)
    waiting.backward()
    assert same(plain_first, [p.grad for p in model.parameters()])
    waiting = None
    gc.collect()
    held = off.ram_bytes()
    assert same(plain_second, grads(model, second)) and off.ram_bytes() == held


def test_an_error_in_the_middle_of_a_step_and_the_step_again(card):
    class Boom(Exception):
        pass

    model = Stack(7)
    batch = inputs(129)
    plain = grads(model, batch)
    off = offloaded(model)
    calls = {"n": 0}

    def fail_on(n):
        def hook(*_):
            calls["n"] += 1
            if calls["n"] == n:
                raise Boom
        return hook

    held = []
    for at in (5, 7 + 3):  # in the forward; in the backward's third recomputation
        calls["n"] = 0
        handles = [b.register_forward_pre_hook(fail_on(at)) for b in model.layers]
        with pytest.raises(Boom) as err:
            grads(model, batch)
        for h in handles:
            h.remove()
        held.append(err)  # the traceback, and the failed graph with it
        assert same(plain, grads(model, batch))
    del held, err
    gc.collect()
    ram = off.ram_bytes()
    assert same(plain, grads(model, batch)) and off.ram_bytes() == ram


def test_branches_nested_checkpoints_and_a_second_backward(card):
    class Nested(nn.Module):
        def __init__(self, owner, blocks):
            super().__init__()
            self.owner, self.blocks = [owner], nn.ModuleList(blocks)

        def forward(self, x, rope):
            for b in self.blocks:
                x = checkpointed(self.owner[0], b, x, rope)
            return x

    class Tree(nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(0)
            self.trunk = Block(64)
            self.left = Nested(self, [Block(64) for _ in range(3)])
            self.right = nn.ModuleList(Block(64) for _ in range(3))

        def forward(self, x, rope):
            x = checkpointed(self, self.trunk, x, rope)
            y = z = x
            y = checkpointed(self, self.left, y, rope)
            for b in self.right:
                z = checkpointed(self, b, z, rope)
            return y * z

    def twice(model, x, rope):
        model.zero_grad(set_to_none=True)
        loss = model(x, rope).square().mean()
        loss.backward(retain_graph=True)
        loss.backward()
        return [p.grad.clone() for p in model.parameters()]

    model = Tree()
    batch = inputs(129)
    plain = twice(model, *batch)
    off = offloaded(model)
    assert same(plain, twice(model, *batch)) and same(plain, twice(model, *batch))
    assert off.take_bytes() >= 2 * 5 * 129 * KIB


def test_slabs_under_threads_never_hand_out_a_place_in_use(card):
    slabs = actoffload.Slabs(expected=lambda: 20)
    errors = []

    def work(seed):
        rng, mine = random.Random(seed), []
        for k in range(300):
            if mine and rng.random() < 0.5:
                saved, mark = mine.pop(rng.randrange(len(mine)))
                if not bool((saved.cpu == mark).all()):
                    errors.append((seed, k))
            else:
                saved = slabs.take(torch.zeros(rng.randrange(1, 40) * 1000, dtype=torch.int32))
                mark = seed * 1000 + k
                saved.cpu.fill_(mark)
                mine.append((saved, mark))
        errors.extend((seed, "end") for saved, mark in mine if not bool((saved.cpu == mark).all()))

    threads = [threading.Thread(target=work, args=(s,)) for s in range(1, 7)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    held = slabs.locked_bytes
    assert slabs.take(torch.zeros(1000)) is not None and slabs.locked_bytes == held  # everything was given back
    assert sum(len(s.saved) for s in slabs.slabs) == 0 or all(r() is None for s in slabs.slabs for r in s.saved)


def test_model_copies_training_side_by_side(card):
    """Data parallel: one thread and one ActivationOffload per model copy."""
    models = [Stack(6) for _ in range(3)]
    batches = [inputs(129, seed=k) for k in range(3)]
    plain = [grads(m, b) for m, b in zip(models, batches)]
    for m in models:
        offloaded(m)
    ok = [True] * 3

    def work(k):
        for _ in range(4):
            ok[k] = ok[k] and same(plain[k], grads(models[k], batches[k]))

    threads = [threading.Thread(target=work, args=(k,)) for k in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert ok == [True] * 3
    assert sum(m.activation_offload.ram_bytes()[0] for m in models) == card.locked


# ------------------------------------------------------------------ too little RAM
def warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]


def test_a_failed_pin_leaves_the_rest_in_ordinary_ram_and_says_so_once(card, caplog):
    model = Stack(20)
    batch = inputs(129)
    plain = grads(model, batch)
    off = offloaded(model)
    card.limit = 1100 * KIB  # the first slab fits, the second does not
    for _ in range(3):
        assert same(plain, grads(model, batch))
    locked, ordinary = off.ram_bytes()
    assert locked == card.locked == 1024 * KIB and ordinary >= 13 * 129 * KIB
    assert off.take_bytes() == 3 * 20 * 129 * KIB  # every input still leaves the GPU
    assert len(card.asked) == 2  # not asked for again after it failed
    said = warnings(caplog)
    assert len(said) == 1 and "no page-locked memory left" in said[0] and "ordinary memory" in said[0]


def test_too_little_ram_free_keeps_the_inputs_on_the_gpu_and_says_so_once(card, caplog):
    model = Stack(6)
    batch = inputs(129)
    plain = grads(model, batch)
    off = offloaded(model)
    card.ram = GIB // 2
    for _ in range(3):
        assert same(plain, grads(model, batch))
    assert off.ram_bytes() == (0, 0) and off.take_bytes() == 0 and card.asked == []
    said = warnings(caplog)
    assert len(said) == 1 and "stay on the GPU" in said[0] and "0.5 GB" in said[0]
    card.ram = 64 * GIB  # RAM again: used again
    assert same(plain, grads(model, batch)) and off.ram_bytes()[0] == card.locked > 0


def test_the_ram_check_keeps_block_swaps_headroom(card, caplog):
    model = Stack(6)
    batch = inputs(129)
    for free, locks in ((4 * GIB + 1024 * KIB, True), (4 * GIB + 100 * KIB, False)):
        off = offloaded(model)
        card.ram, card.locked = free, 0
        grads(model, batch)
        assert (card.locked > 0) is locks and off.ram_bytes()[1] == (0 if locks else off.ram_bytes()[1])
        assert off.take_bytes() == 6 * 129 * KIB
    assert len(warnings(caplog)) == 1 and "4 GB must stay free" in warnings(caplog)[0]


def test_no_memory_of_any_kind_keeps_the_inputs_on_the_gpu(card, monkeypatch, caplog):
    model = Stack(4)
    batch = inputs(129)
    plain = grads(model, batch)
    off = offloaded(model)
    card.limit = 0
    refuse = card.empty

    def empty(*size, **kw):
        if kw.get("dtype") is torch.uint8 and not kw.get("pin_memory"):
            raise RuntimeError("DefaultCPUAllocator: not enough memory")
        return refuse(*size, **kw)

    monkeypatch.setattr(torch, "empty", empty)
    assert same(plain, grads(model, batch)) and off.ram_bytes() == (0, 0)
    assert len(warnings(caplog)) == 1


# ------------------------------------------------------------------ the log and the recovery
def test_the_log_names_the_ram_and_a_step_that_needed_more(caplog):
    from types import SimpleNamespace

    from rulztrainer.trainer import Trainer

    held = {"now": (0, 0)}
    one = SimpleNamespace(take_bytes=lambda: 3 * 10 ** 9, ram_bytes=lambda: held["now"])
    fake = SimpleNamespace(act_offload=[one, one], act_ram=(0, 0))
    with caplog.at_level("INFO", logger="rulztrainer"):
        for step, due, now in ((1, True, (2, 0)), (2, False, (2, 0)), (3, True, (2, 0)), (4, False, (2, 1))):
            held["now"] = tuple(n * 10 ** 9 for n in now)
            Trainer._log_act_offload(fake, step, due)
    start = "Activation offload: 6.00 GB of block inputs sent to RAM in step "
    assert [r.getMessage() for r in caplog.records] == [
        start + "1 (4.00 GB of RAM page-locked for them)", start + "3 (4.00 GB of RAM page-locked for them)",
        start + "4 (4.00 GB of RAM page-locked for them, 2.00 GB of ordinary RAM)"]


def test_lighter_turns_the_offload_off_only_after_a_failed_pin():
    cfg = {"gradient_checkpointing": True, "checkpoint_keep_blocks": -1, "block_swap": 20, "activation_offload": True}
    new, change = R.lighter(cfg, 50, pinning=True)
    assert new == {**cfg, "activation_offload": False} and change.startswith("activation_offload off")
    assert R.lighter(new, 50, pinning=True)[1] == "blocks keeping their activations auto -> 0"  # then as before
    assert R.lighter(cfg, 50)[0]["activation_offload"] is True  # the GPU's own memory: the offload saves some of it
    assert R.pin_failure("AcceleratorError: CUDA error: out of memory")
    assert not R.pin_failure("OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB.")
    assert not R.pin_failure(None)


# ------------------------------------------------------------------ with checkpoint_save_attention
def attention_outputs_kept(compiled):
    """Both options on. Not compiled, PyTorch 2.16 refused the step ("A saved_tensors_hooks context is active around a
    selective activation checkpoint"). Compiled, a block's region saves its trained weights beside its input, and those
    were copied to RAM and back too, though they stay on the GPU anyway."""
    model, batch = Stack(6, block=Attention), inputs(129)
    plain = grads(model, batch)
    model.save_attention = True
    if compiled:
        for block in model.layers:
            compile_save_attention(block, backend="aot_eager")
    off = offloaded(model)
    for _ in range(3):
        assert same(plain, grads(model, batch))
        assert off.take_bytes() == 6 * 129 * KIB


def test_with_the_attention_outputs_kept_only_the_blocks_inputs_go(card):
    """(Compiled: test_selective_checkpoint.py. Once torch.compile has run, PyTorch keeps every module the process
    imports, and the app tests import webui afresh each time: 150 MB a test, over all files after this one.)"""
    attention_outputs_kept(compiled=False)


def test_a_trained_weight_stays_on_the_gpu(card):
    """However big: autograd's hooks see the Parameter itself."""
    off = offloaded(Stack(1))
    weight, hidden = nn.Parameter(torch.ones(64, 64)), torch.ones(64, 64, requires_grad=True)
    assert off._pack(weight) is weight and off.take_bytes() == 0
    assert off._pack(hidden) is not hidden and off.take_bytes() == 16 * KIB


# ------------------------------------------------------------------ on a real GPU
@pytest.mark.skipif(not torch.cuda.is_available(), reason="PyTorch's own streams and allocator")
def test_the_same_gradients_with_the_gpu_far_behind():
    """The order of the work (test_simgpu_actoffload.py checks it on the CPU) on the real thing: long kernels before
    each pass hold the GPU back, so the CPU is as far ahead of it as it is let."""
    model = Stack(12, dim=256).cuda()
    x = torch.randn(4096, 256, device="cuda").requires_grad_()
    rope, slow = torch.randn(4096, 256, device="cuda"), torch.randn(6000, 6000, device="cuda")

    def step():
        model.zero_grad(set_to_none=True)
        for _ in range(4):
            slow @ slow
        loss = model(x, rope).square().mean()
        for _ in range(4):
            slow @ slow
        loss.backward()
        return [p.grad.clone() for p in model.parameters()]

    plain = step()
    off = offloaded(model)
    for _ in range(3):
        for want, got in zip(plain, step(), strict=True):
            torch.testing.assert_close(got, want)
    assert off.take_bytes() == 3 * 12 * 4096 * 256 * 4
