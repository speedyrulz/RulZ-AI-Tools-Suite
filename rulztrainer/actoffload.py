"""Activation offloading (experimental; measured on an RTX 5090, README): checkpointed blocks' saved inputs wait in RAM.

With gradient checkpointing a block keeps only its inputs for the backward (the hidden states, about tokens x hidden
x 2 bytes each), and every checkpointed block's inputs are alive from its forward until the backward reaches it: on
MiniMax H3 at 1 MP about 0.8 GB over its 50 blocks, about 3 GB at 4 MP (estimates). With `activation_offload` they are
copied to pinned CPU memory on a side CUDA stream as the forward saves them, their GPU memory is given back once the
copy is done, and in the backward each block's inputs are copied back just before its recomputation, the next
`ahead` ones streaming in while it runs (the backward goes down the blocks). The freed memory lets
checkpoint_keep_blocks keep more blocks or block_swap swap fewer; it costs the same bytes twice over the PCIe link
per step (out in the forward, back in the backward), next to block swap's own traffic.

How: torch's non-reentrant checkpoint saves its inputs (`_NoopSaveInputs`) before it installs its own saved-tensor
hooks for the block's insides, so saved-tensor hooks wrapped around the `checkpoint()` call see exactly the block's
inputs (checkpointing.checkpointed). Only tensors that need a gradient and hold `min_bytes` or more go: the hidden
states, not the rotary tables, masks and timestep vectors every block shares. Unlike torch's save_on_cpu the copy out
does not stop the CPU (up to the limit below), and nothing waits in the backward that could have streamed in ahead.
(OneTrainer offloads activations the same way since #1476.)
With checkpoint_save_attention the kept attention outputs stay on the GPU: a compiled block hands them to the hooks, but
they need no gradient there, and the others keep them where no hook sees them (checkpointing._SAC_HOOKS). A compiled
block hands its trained weights to the hooks as well. Those stay too: the model holds them on the GPU anyway, so a copy
would free nothing, cost two transfers a step, and take the place of a block's input among the next `ahead` ones.

How much GPU memory waits for the GPU. The CPU queues work and runs ahead of the GPU, and an input's memory is free only
once its copy out has run: with nothing to stop the CPU, as many inputs stayed on the GPU as it was blocks ahead.
- Copy out: a block's inputs are queued, then the CPU waits until the copies of all but the last `max_inflight` blocks
  have run. The inputs of at most that many blocks are held for their copies, however many blocks there are.
- Copy back: as block swap copies weights in (rulztrainer.blockswap, "Where a copy's GPU memory comes from"). The GPU
  tensor is allocated from the compute stream's memory, the side stream fills it once the compute stream has passed
  that point, and the compute stream waits for the copy before the block runs. So the memory is free for the next
  kernels as soon as the trainer lets it go, and the side stream keeps no memory of its own. A copy that went unused (an
  error, a graph that is dropped) is tagged with record_stream as it goes: the side stream may still be writing it.
- An input in ordinary RAM comes back the older way, as block swap's do: into the side stream's memory, tagged with
  record_stream where it is used. That copy holds the CPU until it is done; waiting for the compute stream too would
  leave the GPU idle.
(After OneTrainer's #1649, which caps the run-ahead at two blocks as well.)

How the RAM is taken. PyTorch's pinned-memory allocator rounds every request up to the next power of two
(rulztrainer.blockswap), so inputs pinned one by one took up to twice their size: 256 MB for each 129 MB input of an H3
clip of 12,583 tokens, 12.5 GB over 50 blocks for 6.3 GB (after AkaneTendo25's musubi-tuner, b1d4131). They are packed
into slabs instead (Slabs, one per GPU), sized by block swap's own plan for the blocks still to come: 7.25 GB there.
The slabs are kept from step to step. A slab is filled from its start again only once nothing saved in it is alive:
autograd owns what was saved (_Saved) and the slab holds weak references, so an input that something may still read (a
second forward before the backward, a graph an error left behind) is never written over. A later step that needs more
adds slabs.
Too little RAM never ends the run. A slab is page-locked only while block swap's head-room stays free after it, else it
is ordinary memory (the copies are slower), and with too little RAM for that too the inputs stay on the GPU. Each is
logged once per GPU."""
from __future__ import annotations

import collections
import logging
import threading
import weakref

import torch

from . import blockswap
from .multigpu import norm_device

log = logging.getLogger("rulztrainer")

MIN_BYTES = 1 << 20  # smaller saved inputs stay on the GPU (not worth a copy each way)
RAM_HEADROOM_GB = 1.0  # RAM that must stay free after a slab of ordinary memory (page-locked: PIN_HEADROOM_GB)
_GROWING = threading.Lock()  # one slab at a time: two GPUs' threads must not count the same free RAM as theirs


class _Saved:
    """One offloaded tensor: its copy in a slab, the event that says the copy is done, and the one packed before it
    (a weak reference: autograd's saved inputs own these, so memory goes as the backward frees them)."""

    __slots__ = ("cpu", "locked", "done", "device", "side", "gpu", "loaded", "owner", "prev", "used", "__weakref__")

    def __init__(self, cpu, locked):
        self.cpu, self.locked = cpu, locked  # its place in the slab, free again once this object is gone; page-locked?
        self.done = self.device = self.side = self.prev = None  # set by the pack (side: the stream of its copies)
        self.gpu = None  # streamed back ahead of its unpack
        self.loaded = None  # the event that says that copy is done
        self.owner = None  # the stream whose memory `gpu` took (None: the side stream's own)
        self.used = False  # unpacked (its recomputation ran)

    def __del__(self):
        if self.gpu is not None and self.owner is not None:  # streamed back and never used: it may still be copying in
            self.gpu.record_stream(self.side)


class _Slab:
    """One piece of RAM, filled from its start: its memory, the bytes in use, and weak references to what is there."""

    __slots__ = ("memory", "locked", "size", "used", "saved")

    def __init__(self, memory: torch.Tensor, locked: bool):
        self.memory, self.locked, self.size = memory, locked, memory.numel()
        self.used, self.saved = 0, []


def _slab_cap(n: int) -> int:
    """The largest slab for tensors of n bytes: block swap's, or the first power of two above it that n divides with
    an eighth or less left over (a slab of 1 GiB holds one tensor of 520 MiB, one of 4 GiB holds seven)."""
    cap = blockswap.SLAB_BYTES
    while cap % n > cap // 8:
        cap *= 2
    return cap


class Slabs:
    """The RAM one GPU's saved inputs wait in (see the module docstring). One per GPU, never shared: every copy to and
    from a slab runs on that GPU's side stream in the order it was queued, so a place may be handed out again while the
    GPU has not run the last copies of what was there: the next copy into it is queued behind them. take() may be
    called from any thread (autograd runs the backward in its own).
    expected: () -> about how many tensors one forward saves here (0: not known)."""

    def __init__(self, name: str = "", expected=None):
        self.name, self.expected = name, expected
        self.slabs: list[_Slab] = []
        self.locked_bytes = 0  # page-locked RAM held
        self.ordinary_bytes = 0  # ordinary RAM held in its place
        self.can_lock = True  # until page-locking fails
        self.lock = threading.Lock()
        self._said: set[str] = set()

    def take(self, t: torch.Tensor) -> _Saved | None:
        """Room for a copy of t, kept for it as long as the _Saved returned is alive. None when there is no RAM."""
        n = t.numel() * t.element_size()
        with self.lock:
            alive = 0
            for slab in self.slabs:
                slab.saved = [r for r in slab.saved if r() is not None]
                if not slab.saved:  # nothing saved in it is alive: filled from its start again
                    slab.used = 0
                alive += len(slab.saved)
            slab = next((s for s in self.slabs if blockswap._align(s.used) + n <= s.size), None)
            slab = slab or self._grow(n, alive)
            if slab is None:
                return None
            off = blockswap._align(slab.used)
            saved = _Saved(slab.memory[off:off + n].view(t.dtype).view(t.shape), slab.locked)
            slab.used = off + n
            slab.saved.append(weakref.ref(saved))
            return saved

    def _grow(self, n: int, alive: int) -> _Slab | None:
        """One more slab, for a tensor of n bytes with `alive` others saved: the next one of block swap's plan for the
        tensors this forward still has to save (another round of them when more are alive than one forward saves;
        when that is not known, as many again as are alive)."""
        expected = self.expected() if self.expected is not None else 0
        to_come = expected - alive % expected if expected else alive + 1
        plan, _ = blockswap.plan_slabs([n] * to_come, _slab_cap(blockswap._align(n)))
        with _GROWING:
            slab = self._memory(plan[0])
        if slab is not None:
            self.slabs.append(slab)
        return slab

    def _memory(self, size: int) -> _Slab | None:
        """`size` bytes of RAM: page-locked, else ordinary, else None."""
        free = blockswap.free_ram()

        def room(headroom_gb: float) -> bool:  # (free is None: cannot tell, so try, as block swap does)
            return free is None or free >= size + int(headroom_gb * 2 ** 30)

        why = "no page-locked memory left"
        if self.can_lock and not room(blockswap.PIN_HEADROOM_GB):
            why = f"{free / 1e9:.1f} GB of RAM free, {blockswap.PIN_HEADROOM_GB:.0f} GB must stay free"
        elif self.can_lock:
            try:
                memory = blockswap._pinned_empty(size)
                self.locked_bytes += size
                return _Slab(memory, True)
            except RuntimeError:
                self.can_lock = False  # (asking again for every block of every step would only cost time)
        if room(RAM_HEADROOM_GB):
            try:
                memory = torch.empty(size, dtype=torch.uint8)
                self.ordinary_bytes += size
                self._say("ordinary", "Activation offload%s: not page-locking more RAM (%s); further block inputs wait "
                          "in ordinary memory (copies to and from the GPU are slower)", self.name, why)
                return _Slab(memory, False)
            except (RuntimeError, MemoryError):
                pass
        self._say("gpu", "Activation offload%s: too little RAM free%s for more block inputs; those that do not fit "
                  "stay on the GPU and take GPU memory", self.name, "" if free is None else f" ({free / 1e9:.1f} GB)")
        return None

    def _say(self, what: str, text: str, *args) -> None:
        if what not in self._said:
            self._said.add(what)
            log.warning(text, *args)


class ActivationOffload:
    """Saved-tensor hooks that keep checkpointed blocks' inputs in RAM (see the module docstring). One per model copy;
    CUDA only (`enabled` is False without CUDA, and checkpointed() then skips it). model: the one whose blocks are
    checkpointed, for the slabs' sizes. max_inflight: how many blocks' copies out may be waiting for the GPU."""

    def __init__(self, min_bytes: int = MIN_BYTES, ahead: int = 2, model: torch.nn.Module | None = None,
                 max_inflight: int = 2):
        self.enabled = torch.cuda.is_available()
        self.min_bytes, self.ahead = int(min_bytes), max(0, int(ahead))
        self.model = weakref.ref(model) if model is not None else None  # (weak: the model holds this object)
        self.streams: dict[torch.device, torch.cuda.Stream] = {}
        self.slabs: dict[torch.device, Slabs] = {}
        self.max_inflight = max(1, int(max_inflight))
        self.calls = 0  # checkpoint() calls so far: the inputs of one block belong together
        self.inflight: dict[torch.device, collections.deque] = {}  # (call, the event its last copy out is done at)
        self.last = None  # weak reference to the last packed _Saved
        self.offloaded = 0  # bytes sent to RAM since the last take_bytes()

    def hooks(self):
        """The hooks for one checkpoint() call."""
        self.calls += 1
        return torch.autograd.graph.saved_tensors_hooks(self._pack, self._unpack)

    def take_bytes(self) -> int:
        """Bytes offloaded since the last call (the trainer logs one step's)."""
        n, self.offloaded = self.offloaded, 0
        return n

    def ram_bytes(self) -> tuple[int, int]:
        """RAM the slabs hold: (page-locked, ordinary) bytes."""
        held = list(self.slabs.values())
        return sum(s.locked_bytes for s in held), sum(s.ordinary_bytes for s in held)

    def _expected(self, device: torch.device) -> int:
        """About how many blocks save their inputs from `device` in one forward: the checkpointed ones from the first
        with trained weights on (the inputs of those before it need no gradient)."""
        model = self.model() if self.model is not None else None
        blocks = list(getattr(model, "layers", ()))
        where = getattr(model, "split_assignment", None)  # model_split: the blocks of this GPU
        first = next((i for i, b in enumerate(blocks) if any(p.requires_grad for p in b.parameters())), 0)
        return sum(1 for i, b in enumerate(blocks) if i >= first and not getattr(b, "keep_activations", False)
                   and (where is None or norm_device(where[i]) == str(device)))

    def _slabs(self, device: torch.device) -> Slabs:
        s = self.slabs.get(device)
        if s is None:
            s = self.slabs[device] = Slabs(f" on {device}", lambda: self._expected(device))
        return s

    def _stream(self, device: torch.device) -> torch.cuda.Stream:
        s = self.streams.get(device)
        if s is None:
            s = self.streams[device] = torch.cuda.Stream(device)
        return s

    def _throttle(self, device: torch.device, done) -> None:
        """Let the GPU catch up until only the last max_inflight blocks' copies out are still to run; done: the event of
        the newest copy. Counted in blocks, not tensors: a block may save several inputs (image and text streams), and
        two tensors' worth would have the CPU wait for the block before this one, and the GPU then for the CPU."""
        inflight = self.inflight.setdefault(device, collections.deque())
        if inflight and inflight[-1][0] == self.calls:  # another input of the same block
            inflight.pop()
        inflight.append((self.calls, done))
        while len(inflight) > self.max_inflight:
            inflight.popleft()[1].synchronize()

    def _pack(self, t: torch.Tensor):
        if (not t.is_cuda or not t.requires_grad or t.layout != torch.strided
                or t.numel() * t.element_size() < self.min_bytes
                or isinstance(t, torch.nn.Parameter)):  # a trained weight: on the GPU anyway
            return t
        device = t.device
        src = t if t.is_contiguous() else t.contiguous()
        saved = self._slabs(device).take(src)
        if saved is None:  # no RAM for it: it waits on the GPU, as without the offload
            return t
        cur = torch.cuda.current_stream(device)
        side = self._stream(device)
        ready = torch.cuda.Event()
        ready.record(cur)
        with torch.cuda.stream(side):
            side.wait_event(ready)
            saved.cpu.copy_(src, non_blocking=True)
            saved.done = torch.cuda.Event()
            saved.done.record(side)
        src.record_stream(side)  # its memory is not handed out again before the copy has read it
        saved.device, saved.side, saved.prev = device, side, self.last
        self.last = weakref.ref(saved)
        self.offloaded += src.numel() * src.element_size()
        self._throttle(device, saved.done)
        return saved

    def _load(self, saved: _Saved) -> None:
        """Queue the copy back to the GPU (see the module docstring)."""
        side, loaded = saved.side, torch.cuda.Event()
        if not saved.locked:  # the side stream's memory (record_stream where it is used)
            with torch.cuda.stream(side):
                side.wait_event(saved.done)
                gpu = saved.cpu.to(saved.device, non_blocking=True)
                loaded.record(side)
            saved.gpu, saved.loaded = gpu, loaded
            return
        owner = torch.cuda.current_stream(saved.device)
        gpu = torch.empty_like(saved.cpu, device=saved.device)
        after_alloc = torch.cuda.Event()
        after_alloc.record(owner)
        try:
            with torch.cuda.stream(side):
                side.wait_event(after_alloc)  # every kernel that still uses what was in this memory has run
                side.wait_event(saved.done)
                gpu.copy_(saved.cpu, non_blocking=True)
                loaded.record(side)
        except BaseException:  # the copy may be queued: it lands before the memory is handed out again
            gpu.record_stream(side)
            raise
        saved.gpu, saved.loaded, saved.owner = gpu, loaded, owner

    def _unpack(self, saved):
        if isinstance(saved, torch.Tensor):
            return saved
        if saved.gpu is None:
            self._load(saved)
        cur = torch.cuda.current_stream(saved.device)
        cur.wait_event(saved.loaded)
        gpu = saved.gpu
        if saved.owner is None or not cur == saved.owner:  # the side stream's memory, or another stream's
            gpu.record_stream(cur)
        saved.gpu = saved.loaded = saved.owner = None
        saved.used = True
        prev, n = saved.prev, 0
        while prev is not None and n < self.ahead:  # the blocks the backward reaches next
            p = prev()
            if p is None:
                break
            if p.gpu is None and not p.used:
                self._load(p)
            prev, n = p.prev, n + 1
        return gpu
