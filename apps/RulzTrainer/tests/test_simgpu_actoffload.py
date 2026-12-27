"""Activation offloading's order of work on the GPU, and the memory that waits for it (rulztrainer.actoffload), on the
fake cards of tests/simgpu.py.

Real training steps run on the CPU while their tensors pass for tensors on a card. What would run on the card goes into
a Timeline: every kernel and copy, the stream it is queued on, the memory it reads and writes, and what is sure to have
run before it: its stream's earlier work, the events the stream waited for and what the CPU had waited for. Two uses of
the same memory, at least one of them a write, with neither sure to come first are a Race. So a missing wait is found
whatever the timing, and also when the numbers happen to be right.

The memory comes from a stand-in for PyTorch's caching allocator: what the CPU lets go is handed out again at once, but
only to the stream it was taken on, and memory tagged with record_stream only once that stream has got there. The GPU
runs as late as it can: it has finished only what the CPU waited for, so what waits for the GPU is at its largest."""
import collections
import gc
import threading
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import psutil
import pytest
import torch
from torch import nn
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils.checkpoint import checkpoint
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes
from torch.utils._pytree import tree_leaves

from simgpu import GIB, SimEvent, SimGPU, SimStream
from test_activation_offload import KIB, Attention, Block, Stack, grads, inputs, offloaded, same
from test_selective_checkpoint import Counter
from rulztrainer import actoffload, blockswap
from rulztrainer.checkpointing import checkpointed, set_kept_blocks

INPUT = 129  # KiB of one block's saved input
GPU0, GPU1 = torch.device("cuda:0"), torch.device("cuda:1")


class Race(AssertionError):
    pass


def _join(into, other):
    for stream, n in other.items():
        into[stream] = max(n, into.get(stream, 0))


class Memory:
    """A piece of a card's memory, or one KiB of RAM: the stream it was taken on and its last write and reads."""

    def __init__(self, home=None, size=0):
        self.home, self.size = home, size
        self.wrote, self.read = {}, {}  # stream -> (which of its pieces of work, what that was)
        self.tagged = set()  # record_stream


class Timeline(list):
    """sim.log, read as it is written (see the module docstring). A clock is {stream: how many pieces of its work}."""

    def __init__(self, sim):
        super().__init__()
        self.sim, self.lock, self.here = sim, threading.RLock(), threading.local()
        self.clock = collections.defaultdict(dict)  # stream -> what is sure to have run before its next work
        self.marks = {}  # event -> the stream's clock when it was recorded
        self.done = {}  # what the GPU has finished: only what some thread waited for
        self.live = {}  # storage -> (weak reference to it, its card, its Memory)
        self.ram = {}  # storage of a slab -> (page-locked, its KiBs)
        self.free = collections.defaultdict(list)  # (stream, bytes) -> Memory to hand out
        self.waiting = []  # (Memory, clock): let go by the CPU, handed out once the GPU got there
        self.most_waiting = 0
        self.taken = collections.Counter()  # (stream, bytes) -> how many pieces the allocator holds for it

    def host(self):  # what this thread has waited for
        return self.here.__dict__.setdefault("clock", {})

    def card(self):
        return self.here.__dict__.setdefault("card", GPU0)

    @contextmanager
    def on(self, device):
        """New tensors of this thread are on `device`."""
        before, self.here.card = self.card(), torch.device(device)
        asked, self.here.asked = getattr(self.here, "asked", False), True
        try:
            yield
        finally:
            self.here.card, self.here.asked = before, asked

    # ---------------------------------------------------------------- order
    def append(self, entry):  # what SimGPU's streams and events call
        with self.lock:
            self.collect()
            super().append(entry)
            kind, a, *b = entry
            if kind == "record":
                _join(self.clock[b[0]], self.host())
                self.marks[a] = dict(self.clock[b[0]])
            elif kind == "wait_event":
                _join(self.clock[a], self.marks[b[0]])
            elif kind == "synchronize":
                self.waited(self.marks[a])
            elif kind == "stream_synchronize":
                self.waited(self.clock[a])

    def waited(self, clock):
        _join(self.host(), clock)
        _join(self.done, clock)

    def work(self, stream, what, reads, writes):
        clock = self.clock[stream]
        _join(clock, self.host())
        for memory, before in [(m, m.wrote) for m in reads + writes] + [(m, m.read) for m in writes]:
            for other, (n, was) in before.items():
                if n > clock.get(other, 0):
                    raise Race(f"{what} may run before or during {was}, which uses the same memory")
        n = clock[stream] = clock.get(stream, 0) + 1
        for m in reads:
            m.read[stream] = (n, what)
        for m in writes:
            m.wrote, m.read = {stream: (n, what)}, {}

    # ---------------------------------------------------------------- memory
    def collect(self):
        """Memory whose tensors are gone goes back to the allocator."""
        for key, (ref, _, m) in list(self.live.items()):
            if ref.expired():
                del self.live[key]
                if m.tagged:
                    self.waiting.append((m, {s: self.clock[s].get(s, 0) for s in m.tagged}))
                    m.tagged = set()
                else:
                    self.free[m.home, m.size].append(m)
        self.most_waiting = max(self.most_waiting, sum(m.size >= INPUT * KIB for m, _ in self.waiting))

    def take(self, t, device):
        self.collect()
        still = []
        for m, clock in self.waiting:
            if all(self.done.get(s, 0) >= n for s, n in clock.items()):
                _join(self.host(), clock)  # (the allocator saw its event done)
                self.free[m.home, m.size].append(m)
            else:
                still.append((m, clock))
        self.waiting = still
        stream, size = self.sim.current_streams[device.index], t.numel() * t.element_size()
        if self.free[stream, size]:
            m = self.free[stream, size].pop()
        else:
            m = Memory(stream, size)
            self.taken[stream, size] += 1
        return self.keep(t, device, m)

    def keep(self, t, device, m):
        self.live[t.untyped_storage()._cdata] = (StorageWeakRef(t.untyped_storage()), device, m)
        return m

    def place(self, device, *tensors):
        """Tensors that were on this card before the timeline began."""
        for t in tensors:
            self.keep(t, torch.device(device), Memory(self.sim.default_streams[torch.device(device).index],
                                                      t.numel() * t.element_size()))

    def uses(self, t):
        """The pieces of memory a tensor lies in."""
        key = t.untyped_storage()._cdata
        if key in self.ram:
            at = t.storage_offset() * t.element_size()
            return self.ram[key][1][at // KIB:-(-(at + t.numel() * t.element_size()) // KIB)]
        if key not in self.live:
            self.place(self.card(), t)
        return [self.live[key][2]]

    def device_of(self, t):
        key = t.untyped_storage()._cdata
        return torch.device("cpu") if key in self.ram else self.live[key][1] if key in self.live else self.card()

    def slab(self, t, locked):
        self.ram[t.untyped_storage()._cdata] = (locked, [Memory() for _ in range(-(-t.numel() // KIB))])
        self.here.__dict__.setdefault("slabs", []).append(t)  # (its address is not given out again)

    # ---------------------------------------------------------------- kernels and copies
    def ran(self, func, args, kwargs, out):
        """One PyTorch operation: what it took, read and wrote, on the current stream of its card."""
        with self.lock:
            given = [t for t in tree_leaves((args, kwargs)) if isinstance(t, torch.Tensor)]
            had = {t.untyped_storage()._cdata for t in given}
            new = [t for t in tree_leaves(out) if isinstance(t, torch.Tensor)
                   and t.untyped_storage()._cdata not in had]
            changed = [args[i] for i, a in enumerate(func._schema.arguments)
                       if a.alias_info is not None and a.alias_info.is_write and i < len(args)]
            if not new and not changed:
                return  # a view
            if any(t.dtype is torch.uint8 for t in new):  # (only slabs are bytes)
                for t in new:
                    self.slab(t, locked=False)
                return
            cards = [d for d in map(self.device_of, given) if d.type == "cuda"]
            device = self.card() if getattr(self.here, "asked", False) or not cards else cards[0]
            stream = self.sim.current_streams[device.index]
            reads = [m for t in given if not any(t is c for c in changed) for m in self.uses(t)]
            writes = [m for t in changed for m in self.uses(t)] + [self.take(t, device) for t in new]
            if "empty" in func._schema.name:
                return  # memory only
            others = {self.sim.current_streams[d.index] for d in cards} - {stream}
            for other in others:  # from card to card: each one's stream waits for the other's
                _join(self.clock[stream], self.clock[other])
            self.work(stream, f"{func._schema.name} on {self.name(stream)}", reads, writes)
            for other in others:
                _join(self.clock[other], self.clock[stream])
            if any(k in self.ram and not self.ram[k][0] for k in had):  # a copy with ordinary RAM holds the CPU
                self.waited(self.clock[stream])

    def name(self, stream):
        return f"{stream.device}'s {'compute' if stream in self.sim.default_streams else 'side'} stream"


class Kernels(TorchDispatchMode):
    """This thread's PyTorch operations go to the timeline."""

    def __init__(self, line):
        super().__init__()
        self.line = line

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        self.line.ran(func, args, kwargs or {}, out)
        return out


@contextmanager
def cards():
    """Two fake cards, and the timeline of what they are given to do. In it: `ram_free` is what psutil says is free, and
    a slab beyond `lockable` bytes cannot be page-locked."""
    sim = SimGPU([("RTX 5090", 32), ("RTX 5060 Ti", 16)])
    line = sim.log = Timeline(sim)
    line.ram_free, line.lockable = 512 * GIB, 512 * GIB
    empty, empty_like, to = torch.empty, torch.empty_like, torch.Tensor.to

    def pinned(n):
        line.lockable -= n
        if line.lockable < 0:
            raise RuntimeError("CUDA error: out of memory")
        t = empty(n, dtype=torch.uint8)
        line.slab(t, locked=True)
        return t

    def fake_empty_like(t, *a, device=None, **kw):
        with line.on(device) if device is not None else nullcontext():
            return empty_like(t, *a, **kw)

    def fake_to(t, *a, **kw):
        device = next((torch.device(d) for d in (*a, kw.get("device")) if isinstance(d, (str, torch.device))), None)
        if device is None or device.type != "cuda":
            return to(t, *a, **kw)
        with line.on(device):
            return t.clone()

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(torch.cuda, "_initialized", False)  # (on a PC with a GPU: checkpoint() keeps no real card's seeds)
        mp.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=line.ram_free))
        mp.setattr(blockswap, "_pinned_empty", pinned)
        mp.setattr(blockswap, "SLAB_BYTES", 1024 * KIB)
        mp.setattr(torch, "empty_like", fake_empty_like)
        mp.setattr(torch.Tensor, "to", fake_to)
        mp.setattr(torch.Tensor, "record_stream", lambda t, s: line.uses(t)[0].tagged.add(s), raising=False)
        mp.setattr(torch.Tensor, "device", property(line.device_of), raising=False)
        mp.setattr(torch.Tensor, "is_cuda", property(lambda t: line.device_of(t).type == "cuda"), raising=False)
        with sim.use(), Kernels(line):
            yield line


@pytest.fixture
def line():
    with cards() as line:
        yield line


@pytest.fixture
def patch(line):
    """pytest's monkeypatch, undone before the cards' own patches are (conftest.py's fixtures set that one up first)."""
    with pytest.MonkeyPatch.context() as mp:
        yield mp


def held(line, stream=None):
    """How many pieces of memory the size of a block's input the allocator holds (for one stream)."""
    return sum(n for (s, size), n in line.taken.items() if size == INPUT * KIB and stream in (None, s))


class Boom(Exception):
    pass


def fail_on(model, n):
    """The n-th block to run (forward and recomputations counted together) raises Boom. Returns what undoes it."""
    calls = {"n": 0}

    def hook(*_):
        calls["n"] += 1
        if calls["n"] == n:
            raise Boom

    hooks = [b.register_forward_pre_hook(hook) for b in model.layers]
    return lambda: [h.remove() for h in hooks]


# ------------------------------------------------------------------ the memory that waits for the GPU
def test_what_waits_for_the_gpu_does_not_grow_with_the_blocks():
    """With the GPU far behind, every input the CPU had let go was still held for its copy, and every copy back until
    the compute stream had passed its block (34 pieces of memory for 20 blocks, 39 of them waiting at one time or
    another): the memory the option is there to free. Now both are the same for 6 blocks and for 20."""
    took = {}
    for n, kept in ((6, 0), (20, 0), (6, 2), (20, 2)):
        with cards() as line:
            model = Stack(n)
            set_kept_blocks(model, range(n - kept, n))
            offloaded(model)
            for step in range(3):
                grads(model, inputs(INPUT, seed=step))
            took[n, kept] = (held(line), line.most_waiting)
    assert took[20, 0] == took[6, 0] and took[20, 2] == took[6, 2]
    assert all(waiting <= 3 for _, waiting in took.values())  # max_inflight, and the last of the step before


def test_the_side_stream_keeps_no_memory_of_its_own(line):
    """A copy back lay in memory only the side stream could use again: a second pool beside the compute stream's."""
    model = Stack(6)
    off = offloaded(model)
    grads(model, inputs(INPUT))
    assert off.take_bytes() == 6 * INPUT * KIB
    assert held(line, off.streams[GPU0]) == 0 and held(line, line.sim.default_streams[0]) == held(line)


class Several(nn.Module):
    """Blocks that each save three inputs, as a model with an image, a text and an audio stream does."""

    def __init__(self, n):
        super().__init__()
        torch.manual_seed(0)
        self.layers = nn.ModuleList(nn.ModuleList(Block(64) for _ in range(3)) for _ in range(n))
        self.start = lambda: None  # called as a block starts

    def forward(self, x, rope):
        streams = (x, x * 2, x * 3)
        for parts in self.layers:
            def run(*xs, parts=parts):
                self.start()
                return tuple(b(x, rope) for b, x in zip(parts, xs))
            streams = checkpointed(self, run, *streams)
        return sum(streams)


@pytest.mark.parametrize("cap", [1, 2, 4])
@pytest.mark.parametrize("make", [Stack, Several])
def test_the_cpu_stays_at_most_max_inflight_blocks_ahead(line, make, cap):
    """And no less: when the CPU starts a block, the GPU has all of the `cap` blocks before it still to do. Counting
    copies, not blocks, the CPU waited for the block before when each saves several inputs, and the GPU for the CPU."""
    model = make(8)
    offloaded(model, max_inflight=cap)
    compute, starts, done = line.sim.default_streams[0], [], []

    def start(*_):
        starts.append(line.clock[compute].get(compute, 0))
        done.append(line.done.get(compute, 0))

    if make is Stack:
        for b in model.layers:
            b.register_forward_pre_hook(start)
    else:
        model.start = start
    x, rope = inputs(INPUT)
    loss = model(x, rope).square().mean()
    assert len(starts) == 8 and done[:cap] == [0] * cap
    # the inputs' copies run at the start of a block: the GPU got as far as the start of the block `cap` before
    assert done[cap:] == starts[:-cap]
    loss.backward()


# ------------------------------------------------------------------ the order of the work
def _twice(model, x, rope):
    model.zero_grad(set_to_none=True)
    loss = model(x, rope).square().mean()
    loss.backward(retain_graph=True)
    loss.backward()
    return [p.grad.clone() for p in model.parameters()]


class Tree(nn.Module):
    """A checkpoint inside a checkpoint, beside a second branch."""

    def __init__(self, block=Block):
        super().__init__()
        torch.manual_seed(0)
        self.trunk = block(64)
        self.left, self.right = (nn.ModuleList(block(64) for _ in range(4)) for _ in range(2))

    def _left(self, x, rope):
        for b in self.left:
            x = checkpointed(self, b, x, rope)
        return x

    def forward(self, x, rope):
        x = checkpointed(self, self.trunk, x, rope)
        y, z = checkpointed(self, self._left, x, rope), x
        for b in self.right:
            z = checkpointed(self, b, z, rope)
        return y * z


class Permuted(Stack):
    """Hidden states that are not contiguous (PAN 2's, from its patch embedding): a contiguous copy goes to RAM."""

    def forward(self, x, rope):
        def run(x, block):
            return x + block(torch.nn.functional.layer_norm(x, x.shape[-1:]), rope)

        x = x.view(4, -1, 64).transpose(0, 1)
        rope = rope.view(4, -1, 64).transpose(0, 1).contiguous()
        for block in self.layers:
            assert not x.is_contiguous()
            x = checkpointed(self, run, x, block)
        return x


@pytest.mark.parametrize("step", ["plain", "kept", "accumulation", "sizes", "nested", "several", "permuted"])
def test_no_two_uses_of_the_same_memory_race(line, step):
    """Steps after steps with the same numbers as without the offload, and no Race: no copy reads an input before its
    kernels are done, none is read before its copy has landed, and neither the GPU's memory nor a place in a slab is
    used again while a copy out of it or into it is still to run."""
    make = {"nested": Tree, "several": lambda: Several(6), "permuted": lambda: Permuted(6)}.get(step, lambda: Stack(9))
    model, run = make(), _twice if step == "nested" else grads
    if step == "kept":
        set_kept_blocks(model, [6, 7, 8])
    batches = [inputs(INPUT, seed=k) for k in range(3)]
    if step == "sizes":
        batches = [inputs(kib, seed=kib) for kib in (INPUT, 260, 33)]
    steps = [batches] * 2 if step == "accumulation" else [b if run is not grads else [b] for b in batches * 2]
    plain = [run(model, *s) for s in steps]
    off = offloaded(model)
    assert all(same(want, run(model, *s)) for want, s in zip(plain, steps))
    assert off.take_bytes() > 0


class Chunked(Attention):
    """A plain checkpoint inside the block, as MiniMax H3's ffn_chunk_rows makes."""

    def forward(self, x, rope):
        x = super().forward(x, rope)
        return x + torch.cat([checkpoint(self.a, part, use_reentrant=False) for part in x.split(200)])


@pytest.mark.parametrize("step", ["plain", "kept", "accumulation", "sizes", "nested", "chunks"])
def test_the_same_with_the_attention_outputs_kept(line, step):
    """activation_offload with checkpoint_save_attention, not compiled (PyTorch 2.16 refused the pair): the numbers of
    a step without either, attention runs once per block, and only the blocks' inputs go to RAM."""
    model = Tree(Attention) if step == "nested" else Stack(9, block=Chunked if step == "chunks" else Attention)
    if step == "kept":
        set_kept_blocks(model, [6, 7, 8])
    batches = [inputs(INPUT, seed=k) for k in range(3)]
    if step == "sizes":
        batches = [inputs(kib, seed=kib) for kib in (INPUT, 260, 33)]
    steps = [batches] * 2 if step == "accumulation" else [[b] for b in batches * 2]
    plain = [grads(model, *s) for s in steps]
    model.save_attention = True
    off = offloaded(model)
    calls = {"kept": 6, "nested": 10}.get(step, 9)  # checkpoint() calls of one forward, each with one input
    for want, s in zip(plain, steps):
        with Counter() as attention:
            assert same(want, grads(model, *s))
        assert attention.n == 9 * len(s)
        assert off.take_bytes() == calls * sum(x.numel() * x.element_size() for x, _ in s)


@pytest.mark.parametrize("wait", ["ready", "after_alloc", "loaded", "tag_out", "tag_unused"])
def test_every_wait_is_needed(line, patch, wait):
    """The timeline sees each of the waits missing: before the copy out for the kernels that write the input, before the
    copy back for those that still use its memory, before the block for its copy; and the two tags that keep memory
    from being used again under a copy (out, and back but never used)."""
    model = Stack(9)
    off = offloaded(model)
    compute, real, inside = line.sim.default_streams[0], SimStream.wait_event, []
    for name in ("_pack", "_load"):
        def step(arg, name=name, run=getattr(off, name)):
            inside.append(name)
            try:
                return run(arg)
            finally:
                inside.pop()
        setattr(off, name, step)

    def wait_event(stream, event):
        side_waits = stream is not compute and event.recorded_on is compute
        if not {"ready": side_waits and inside[-1:] == ["_pack"], "loaded": stream is compute,
                "after_alloc": side_waits and inside[-1:] == ["_load"]}.get(wait):
            real(stream, event)

    patch.setattr(SimStream, "wait_event", wait_event)
    if wait == "tag_out":
        patch.setattr(torch.Tensor, "record_stream", lambda t, s: None)
    if wait == "tag_unused":
        patch.delattr(actoffload._Saved, "__del__")

    def steps():
        undo = fail_on(model, 9 + 3)  # the third recomputation: two inputs have been streamed in for nothing
        with pytest.raises(Boom):
            grads(model, inputs(INPUT))
        undo()
        gc.collect()
        grads(model, inputs(INPUT))

    with pytest.raises(Race):
        steps()


@pytest.mark.parametrize("at", [1, 5, 9, 10, 12, 18])
def test_an_error_anywhere_and_the_step_again(line, at):
    """In the forward (blocks 1 to 9), or in the backward's recomputations (10 to 18) with the next inputs on their way
    back to the GPU: what was let go is not used again under a copy, and the next step is right and takes no more."""
    model, batch = Stack(9), inputs(INPUT)
    plain = grads(model, batch)
    offloaded(model)
    assert same(plain, grads(model, batch)) and same(plain, grads(model, batch))
    before = held(line)
    for _ in range(3):
        undo = fail_on(model, at)
        with pytest.raises(Boom):
            grads(model, batch)
        undo()
        gc.collect()
        assert same(plain, grads(model, batch))
    assert held(line) <= before + 5  # (the error keeps a few pieces waiting for the GPU, the same ones every time)


def test_an_error_between_forward_and_backward(line):
    """The forward's graph is dropped with copies out still queued, and the step trained again."""
    model, batch = Stack(9), inputs(INPUT)
    plain = grads(model, batch)
    off = offloaded(model)
    loss = model(*batch).square().mean()
    slabs = [s.memory for s in off.slabs[GPU0].slabs]
    del loss
    gc.collect()
    assert same(plain, grads(model, batch)) and same(plain, grads(model, batch))
    assert len(off.slabs[GPU0].slabs) == len(slabs)  # the same places, written again behind the copies still queued


def test_a_graph_that_waits_through_other_steps(line):
    model = Stack(7)
    first, second = inputs(INPUT, seed=1), inputs(INPUT, seed=2)
    plain_first, plain_second = grads(model, first), grads(model, second)
    offloaded(model)
    model.zero_grad(set_to_none=True)
    waiting = model(*first).square().mean()
    assert same(plain_second, grads(model, second)) and same(plain_second, grads(model, second))
    model.zero_grad(set_to_none=True)
    waiting.backward()
    assert same(plain_first, [p.grad for p in model.parameters()])


@pytest.mark.parametrize("offload, keep", [(True, False), (False, True), (True, True)])
def test_beside_block_swap(line, offload, keep):
    """Both copy on side streams of their own, and both take the memory of what they copy in from the compute stream.
    keep: with checkpoint_save_attention, not compiled. The swap's hooks run inside the checkpoint, and a recompute
    copies in weights the forward found copied ahead: from PyTorch 2.13 on a selective checkpoint refuses work its
    forward did not do, and the first backward raised. So the swapped blocks get the plain one."""
    model, batch = Stack(9, block=Attention), inputs(INPUT)
    for block in model.layers:
        block.a.requires_grad_(False)

    def step():
        model.zero_grad(set_to_none=True)
        model(*batch).square().mean().backward()
        return [p.grad.clone() for p in model.parameters() if p.requires_grad]

    plain = step()
    with _disable_current_modes():  # (setting it up is no work for the timeline)
        swap = blockswap.BlockSwap(model, range(5), GPU0)
    model.save_attention = keep
    off = offloaded(model) if offload else None
    for _ in range(3):
        with Counter() as attention:
            assert same(plain, step())
        assert attention.n == 9 + (5 if keep else 9)
    assert swap.pinned_blocks == set(range(5)) and not swap.ready
    if offload:
        assert swap.stream is not off.streams[GPU0] and held(line, off.streams[GPU0]) == 0


# ------------------------------------------------------------------ several GPUs
def test_a_model_copy_per_gpu_in_threads_of_their_own(line):
    """Data parallel: one thread, one ActivationOffload and one side stream per model copy."""
    models = [Stack(7) for _ in range(2)]
    batches = [inputs(INPUT, seed=k) for k in range(2)]
    plain = []
    for k, (model, batch) in enumerate(zip(models, batches)):
        with line.on(f"cuda:{k}"):
            line.here.asked = False
            line.place(f"cuda:{k}", *model.parameters(), *batch)
            plain.append(grads(model, batch))
        offloaded(model)
    right, errors, go = [0, 0], [], threading.Barrier(2)

    def work(k):
        try:
            line.here.card = torch.device("cuda", k)
            with Kernels(line):
                go.wait()
                for _ in range(4):
                    right[k] += same(plain[k], grads(models[k], batches[k]))
        except BaseException as e:  # noqa: BLE001 (a Race in a thread fails the test, not the thread)
            errors.append(e)

    threads = [threading.Thread(target=work, args=(k,)) for k in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == [] and right == [4, 4]
    for k, model in enumerate(models):
        side, = model.activation_offload.streams.values()
        assert side.device == torch.device("cuda", k) and held(line, side) == 0
        waited = {e[1].recorded_on for e in line if e[0] == "synchronize"}
        assert side in waited  # (each thread waited for its own GPU's copies)


class Move(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, line, device):
        ctx.line, ctx.back = line, x.device
        with line.on(device):
            return x.clone()

    @staticmethod
    def backward(ctx, g):
        with ctx.line.on(ctx.back):
            return g.clone(), None, None


def test_one_model_over_two_gpus(line):
    """Model split: each GPU has its own slabs, side stream and count of blocks in flight, and the last block's
    recomputation on one GPU streams in the inputs of the blocks before it on the other."""
    class Split(Stack):
        def forward(self, x, rope):
            for block, device in zip(self.layers, self.split_assignment):
                if str(x.device) != device:
                    x = Move.apply(x, line, device)
                x = checkpointed(self, block, x, ropes[device])
            return x

    model = Split(12)
    model.split_assignment = ["cuda:0"] * 7 + ["cuda:1"] * 5
    x, rope = inputs(INPUT)
    ropes = {"cuda:0": rope, "cuda:1": rope.detach().clone()}
    line.place(GPU0, x, rope)
    line.place(GPU1, ropes["cuda:1"])
    for block, device in zip(model.layers, model.split_assignment):
        line.place(device, *block.parameters())
    plain = grads(model, (x, rope))
    off = offloaded(model)
    for _ in range(3):
        assert same(plain, grads(model, (x, rope)))
    assert set(off.streams) == set(off.slabs) == set(off.inflight) == {GPU0, GPU1}
    assert all(len(q) <= off.max_inflight for q in off.inflight.values())
    assert all(held(line, s) == 0 for s in off.streams.values())


# ------------------------------------------------------------------ the paths beside it
@pytest.mark.parametrize("lockable, on_side", [(0, 20), (1024 * KIB, 13)])
def test_inputs_in_ordinary_ram_come_back_the_older_way(line, patch, lockable, on_side):
    """That copy holds the CPU until it is done. Were it to wait for the compute stream as well, the GPU would have
    nothing queued behind it: it goes into the side stream's memory, tagged for the compute stream where it is used."""
    model, batch = Stack(20), inputs(INPUT)
    plain = grads(model, batch)
    line.lockable = lockable
    off = offloaded(model)
    side, compute, tags = off._stream(GPU0), line.sim.default_streams[0], []
    tag = torch.Tensor.record_stream
    patch.setattr(torch.Tensor, "record_stream", lambda t, s: (tags.append((line.uses(t)[0].home, s)), tag(t, s)))
    loss = model(*batch).square().mean()
    forward = len(line)
    assert tags == [(compute, side)] * 20
    tags.clear()
    model.zero_grad(set_to_none=True)
    loss.backward()
    assert same(plain, [p.grad for p in model.parameters()])
    assert tags == [(side, compute)] * on_side
    after_alloc = [e for e in line[forward:] if e[0] == "wait_event" and e[1] is side and e[2].recorded_on is compute]
    assert len(after_alloc) == 20 - on_side


def test_running_out_of_gpu_memory_for_a_copy_back_queues_nothing(line, patch):
    model, batch = Stack(9), inputs(INPUT)
    plain = grads(model, batch)
    off = offloaded(model)
    real, calls = torch.empty_like, []

    def full(t, *a, device=None, **kw):
        calls.append(len(line))
        if len(calls) == 4:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory (simulated)")
        return real(t, *a, device=device, **kw)

    patch.setattr(torch, "empty_like", full)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        grads(model, batch)
    side = off.streams[GPU0]
    assert not [e for e in line[calls[3]:] if side in e[1:]]
    gc.collect()
    assert same(plain, grads(model, batch)) and same(plain, grads(model, batch))


def test_an_error_while_a_copy_back_is_queued_keeps_its_memory_until_it_has_landed(line, patch):
    model, batch = Stack(9), inputs(INPUT)
    plain = grads(model, batch)
    off = offloaded(model)
    model.zero_grad(set_to_none=True)
    loss = model(*batch).square().mean()
    saved, side, compute, real = off.last(), off.streams[GPU0], line.sim.default_streams[0], SimEvent.record

    def record(event, stream=None):
        if stream is side:
            raise RuntimeError("CUDA error (simulated)")
        real(event, stream)

    patch.setattr(SimEvent, "record", record)
    with pytest.raises(RuntimeError, match="simulated"):
        off._load(saved)  # its copy is queued, the event after it fails
    patch.setattr(SimEvent, "record", real)
    assert saved.gpu is None and saved.loaded is None
    line.collect()
    memory, clock = line.waiting[-1]
    assert memory.home is compute and clock == {side: line.clock[side][side]}
    loss.backward()
    assert same(plain, [p.grad for p in model.parameters()])


def test_a_copy_used_on_another_stream_is_tagged_for_it(line):
    """The trainer runs every pass on one stream, so this only guards a later change."""
    model, batch = Stack(5), inputs(INPUT)
    plain = grads(model, batch)
    off = offloaded(model)
    x = model(*batch)
    saved = off.last()
    other = torch.cuda.Stream(GPU0)
    off._load(saved)
    with torch.cuda.stream(other):
        gpu = off._unpack(saved)
    assert line.uses(gpu)[0].tagged == {other} and line.uses(gpu)[0].home is line.sim.default_streams[0]
    model.zero_grad(set_to_none=True)
    x.square().mean().backward()
    assert same(plain, [p.grad for p in model.parameters()])


def test_an_input_that_did_not_fit_in_ram_is_not_waited_for(line):
    model, batch = Stack(5), inputs(INPUT)
    plain = grads(model, batch)
    line.ram_free = GIB // 2
    off = offloaded(model)
    start = len(line)
    assert same(plain, grads(model, batch)) and off.take_bytes() == 0 and off.inflight == {}
    assert not [e for e in line[start:] if e[0] == "synchronize"]
