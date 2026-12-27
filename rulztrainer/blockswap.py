"""Block swap: the frozen weights of some DiT blocks live in system RAM and stream to the GPU when the block runs.

For a card the model does not fit (after musubi-tuner's block swap, H2D-only mode). The LoRA (or LoKr) adapters, the
rest of the model and the activations stay on the GPU; `block_swap` blocks' frozen weights (their quantized or bf16
Linears, norms, biases) are held in page-locked CPU memory. A forward pre-hook copies a block's weights to the GPU
right before it runs and a forward hook lets them go right after, so at most two swapped blocks' weights are on the
GPU at a time: the one running and the next one, copied in on a side CUDA stream while the current block computes.

Where a copy's GPU memory comes from. GPU work is asynchronous: the CPU queues the blocks' kernels and runs ahead of
the GPU (about 4 blocks in the backward). A copy's GPU tensors are allocated while the compute stream (the stream
current when the hook runs) is current, all of a block's tensors first, so an allocation that runs out of memory
leaves nothing queued; an event is recorded on the compute stream right after. The side stream waits for that event,
copies from pinned RAM and records a second event, which the compute stream waits for before the block's kernels. The
memory belongs to the compute stream's pool, so a copy the trainer lets go is reusable at once, in the compute
stream's order: the next copy into that memory waits until the GPU has passed every kernel queued before its
allocation, the last reads of the old contents among them. So the GPU holds only the copies the trainer holds (the
running block's and the next one), however far the CPU runs ahead, and the side stream keeps no memory cache of its
own. Before prefetched copies are dropped unused (reset, remove), the CPU waits for everything queued on the side
stream: the compute stream could otherwise reuse memory the side stream is still writing into, and the norm offsets
a sampling LoRA writes into the pinned weights after reset() must not change RAM a queued copy still reads.

Blocks with any weight in ordinary (pageable) RAM, because pinning was refused or failed partway, keep the older way:
the copy is allocated on the side stream and tagged with record_stream where it is used, so its memory is reusable
only once the compute stream has passed that point (while the CPU runs ahead it stays reserved, and the side stream
keeps a cache). A copy from pageable RAM holds the CPU until it is done; with the wait above the GPU would sit idle
during every copy. For both kinds an event is recorded as each swapped block finishes, and before streaming in another
block the CPU waits for all but the last `max_inflight` of them (only blocks whose forward hook runs count, so this
limits the forward, not the backward's recomputation).

Frozen weights never change, so nothing is ever copied back (host to device only). Gradient checkpointing makes it
work in training: a checkpointed block keeps no weights for its backward; the recomputation in the backward runs the
block again, the hook streams its weights in again, and autograd releases them when that block's backward is done.
A recomputation can stop early (non-reentrant checkpointing stops as soon as it has the tensors the backward
needs), so a block's forward hook may never run then: each pre-hook also releases any other swapped block still
holding its GPU copy. The swapped blocks are the first `block_swap` blocks of the DiT (they always run checkpointed; the blocks that keep
their activations, rulztrainer.checkpointing, are the last ones). The prefetch follows the direction the blocks run in:
forward up, the backward's recomputation down.

How the pinned RAM is taken. PyTorch's pinned-memory allocator rounds every request up to the next power of two
(torch 2.9 to 2.15 by default), and the weights of the large DiTs all sit just above one: MiniMax H3's int8 block is
385 MB in four Linears (qkv, out, fc1, fc2) that each pinned on its own took 604 MB, 57% more page-locked RAM than the
weights, which the RAM check and the log line did not count (after AkaneTendo25's musubi-tuner, 1ec9888). So the
weights are packed into slabs whose sizes are powers of two (plan_slabs): 1 GiB each while at least that much is left
to place, then smaller ones, the largest power of two that is still to place, block by block and first fit, each
block's largest tensors first. The allocator rounds nothing, and what is lost is the space at the end of each slab
that the next tensor did not fit into: 3 to 9% over H3's int8 weights with 4 to 48 blocks swapped (7 to 9% in bf16,
1 to 4% in nvfp4), against 57% before. The RAM check counts the slabs as planned.
Slabs are taken one at a time, each filled before the next is asked for, so a failure leaves the blocks already done
pinned, and weights already in ordinary RAM are let go as their copies land.

Costs: the swapped weights in RAM (pinned), and their transfer twice per step (forward and recomputation), mostly
hidden behind the blocks' compute when the PCIe link keeps up. Not with model_split, data parallel or a full fine-tune;
torch.compile only with block_swap_compile (experimental: the swapped blocks compile their forward only, so these
hooks run eagerly around it)."""
from __future__ import annotations

import collections
import logging

import torch
from torch import nn

log = logging.getLogger("rulztrainer")

PIN_HEADROOM_GB = 4.0  # RAM that must stay free after pinning (pinned memory cannot be paged out)
SLAB_BYTES = 1 << 30  # the largest pinned slab (a power of two: the allocator rounds requests up to one)
SLAB_ALIGN = 1024  # where in a slab a tensor may start (a multiple of every element size)


def _pow2_ceil(n: int) -> int:
    return 1 << max(0, (int(n) - 1).bit_length())


def _pow2_floor(n: int) -> int:
    return 1 << (int(n).bit_length() - 1) if n > 0 else 0


def _align(n: int) -> int:
    return -(-int(n) // SLAB_ALIGN) * SLAB_ALIGN


def plan_slabs(sizes, slab_bytes: int | None = None) -> tuple[list[int], list[tuple[int, int]]]:
    """Pinned slabs for tensors of `sizes` bytes, placed in the order given: (the slabs' sizes, (slab, byte offset) of
    each tensor). First fit; a new slab is the largest power of two that is still to place, at most slab_bytes (a
    power of two), or the power of two above a tensor bigger than that. Offsets are multiples of SLAB_ALIGN."""
    cap = int(slab_bytes or SLAB_BYTES)
    slabs: list[list[int]] = []  # [size, bytes used]
    where: list[tuple[int, int]] = []
    left = sum(_align(n) for n in sizes)
    for n in sizes:
        n = int(n)
        for k, slab in enumerate(slabs):
            off = _align(slab[1])
            if off + n <= slab[0]:
                break
        else:
            k, off = len(slabs), 0
            slabs.append([max(_pow2_ceil(n), min(cap, _pow2_floor(left))), 0])
        slabs[k][1] = off + n
        where.append((k, off))
        left -= _align(n)
    return [size for size, _ in slabs], where


def free_ram() -> int | None:
    """Bytes of system RAM free now; None when it cannot be told."""
    try:
        import psutil
        return psutil.virtual_memory().available
    except Exception:
        return None


def _pinned_empty(nbytes: int) -> torch.Tensor:
    """One pinned slab (bytes). Raises RuntimeError when no page-locked memory is left."""
    return torch.empty(int(nbytes), dtype=torch.uint8, pin_memory=True)


def _layout(t: torch.Tensor) -> tuple[tuple, tuple, int]:
    """(shape, strides, bytes) a pinned copy of t takes: t's own strides when they cover its storage densely (as
    pin_memory keeps them), else contiguous ones."""
    shape = tuple(t.shape)
    stride = tuple(t.stride())
    if any(s < 0 for s in stride) or 1 + sum((d - 1) * s for d, s in zip(shape, stride)) != t.numel():
        stride, step = [], 1
        for d in reversed(shape):
            stride.insert(0, step)
            step *= max(1, d)
        stride = tuple(stride)
    return shape, stride, t.numel() * t.element_size()


def _get(mod: nn.Module, name: str, is_buffer: bool) -> torch.Tensor:
    return mod._buffers[name] if is_buffer else getattr(mod, name)


def _frozen_tensors(block: nn.Module):
    """(module, name, is_buffer, tensor) of every frozen tensor of a block: parameters without requires_grad, and
    buffers (a quantized Linear's int8 / fp4 data and scales). Trainable adapter weights stay where they are."""
    for mod in block.modules():
        for name, p in mod.named_parameters(recurse=False):
            if p is not None and not p.requires_grad and p.numel():
                yield mod, name, False, p
        for name, b in mod.named_buffers(recurse=False):
            if b is not None and b.numel():
                yield mod, name, True, b


def frozen_block_gb(model: nn.Module) -> list[float]:
    """GiB of frozen weights in each of model.layers, wherever they are now: what block swap moves to RAM for that
    block. Sizes only (no tensor is read or moved); the measured record keeps them (rulztrainer.measured)."""
    return [round(sum(t.numel() * t.element_size() for _, _, _, t in _frozen_tensors(block)) / 2 ** 30, 4)
            for block in model.layers]


def _set(mod: nn.Module, name: str, is_buffer: bool, t: torch.Tensor) -> None:
    if is_buffer:
        mod._buffers[name] = t
    else:
        getattr(mod, name).data = t


class BlockSwap:
    """Streams the frozen weights of `model.layers[i]` for i in `indices` from pinned CPU memory to `device`."""

    def __init__(self, model: nn.Module, indices, device, prefetch: bool = True, pin: bool = True,
                 max_inflight: int = 2):
        self.model = model
        self.device = torch.device(device)
        self.indices = sorted(int(i) for i in indices)
        self.cuda = self.device.type == "cuda"
        self.prefetch = prefetch and self.cuda
        self.stream = torch.cuda.Stream(self.device) if self.prefetch else None
        self.queued = False  # copies queued on the side stream since the CPU last waited for all of it (_wait_unused)
        self.entries: dict[int, list] = {}  # block -> [(module, name, is_buffer, cpu tensor)]
        # block -> (gpu tensors, the event they are copied at, the stream whose memory they took or None): copied ahead
        self.ready: dict[int, tuple] = {}
        self.last: int | None = None
        self.down = False  # the direction of the last move: down while the recomputation runs the blocks backwards
        self.installed: set[int] = set()  # swapped blocks whose modules hold their GPU copies right now
        self.max_inflight = max(1, int(max_inflight))
        self.inflight: collections.deque = collections.deque()  # events of swapped blocks the GPU may still be running
        self.bytes = 0
        self.pinned = False  # whether the swapped blocks' weights ended up in page-locked memory
        self.pinned_bytes = 0  # bytes of swapped weights in pinned RAM
        self.locked_bytes = 0  # the pinned RAM they take: the slabs' sizes (module docstring)
        self.slabs: list[torch.Tensor] = []
        self.pinned_blocks: set[int] = set()  # every weight page-locked: copies take the compute stream's memory
        self.hooks = []
        rows_of = {i: [(mod, name, is_buf) for mod, name, is_buf, _ in _frozen_tensors(model.layers[i])]
                   for i in self.indices}  # (no tensors held: those in ordinary RAM go once their copy is pinned)
        placed: dict[tuple[int, int], torch.Tensor] = {}  # (block, row) -> its pinned copy
        tried = pin_failed = False
        if pin and self.cuda:
            plan = self._plan_pinning(rows_of)
            if self._enough_ram_to_pin(plan):
                tried = True
                pin_failed = not self._pin(plan, rows_of, placed)
        for i in self.indices:
            block = model.layers[i]
            rows = []
            for j, (mod, name, is_buf) in enumerate(rows_of[i]):
                cpu = placed.get((i, j))
                if cpu is None:  # not pinned (pin=False, too little RAM, or after a failure): ordinary RAM
                    cpu = _get(mod, name, is_buf).detach().to("cpu")
                    _set(mod, name, is_buf, cpu)
                rows.append((mod, name, is_buf, cpu))
                self.bytes += cpu.numel() * cpu.element_size()
            self.entries[i] = rows
            if tried and all((i, j) in placed for j in range(len(rows))):  # (not a block pinning failed partway)
                self.pinned_blocks.add(i)
            block._rz_swap_index = i
            self.hooks.append(block.register_forward_pre_hook(self._pre))
            self.hooks.append(block.register_forward_hook(self._post))
        self.pinned = self.pinned_bytes > 0 and not pin_failed
        if tried and not pin_failed:
            log.info("Block swap: %.1f GB of swapped weights pinned (page-locked) in %d slab(s) of %.1f GB",
                     self.pinned_bytes / 1e9, len(self.slabs), self.locked_bytes / 1e9)
        self._place_rest()
        if self.cuda:
            torch.cuda.empty_cache()

    def _plan_pinning(self, rows_of: dict) -> dict:
        """Where each swapped weight goes in the pinned slabs (plan_slabs: block by block, each block's largest tensors
        first). {"sizes": the slabs' sizes, "items": for each slab [(block, row, byte offset, shape, strides)],
        "cpu": for each slab the bytes of weights now in ordinary RAM it lets go once filled, "data": the weights'
        bytes}. Reads sizes and places only."""
        order, layouts = [], []
        for i in self.indices:
            rows = [(j, _layout(_get(*row))) for j, row in enumerate(rows_of[i])]
            for j, lay in sorted(rows, key=lambda r: -r[1][2]):
                order.append((i, j))
                layouts.append(lay)
        sizes, where = plan_slabs([lay[2] for lay in layouts])
        items: list[list] = [[] for _ in sizes]
        cpu = [0] * len(sizes)
        for (i, j), (shape, stride, n), (k, off) in zip(order, layouts, where):
            items[k].append((i, j, off, shape, stride))
            if _get(*rows_of[i][j]).device.type == "cpu":
                cpu[k] += n
        return {"sizes": sizes, "items": items, "cpu": cpu, "data": sum(lay[2] for lay in layouts)}

    @torch.no_grad()
    def _pin(self, plan: dict, rows_of: dict, placed: dict) -> bool:
        """The swapped weights copied into pinned slabs as planned, one slab at a time, each filled before the next is
        asked for. False when a slab could not be had (no page-locked memory left): the weights not placed by then
        stay in ordinary RAM (pageable works, just slower to copy)."""
        for k, size in enumerate(plan["sizes"]):
            try:
                slab = _pinned_empty(size)
            except RuntimeError:
                log.warning("Block swap: pinning failed after %.1f GB (no page-locked memory left); the rest of the "
                            "swapped weights stay in ordinary memory (copies to the GPU are slower)",
                            self.pinned_bytes / 1e9)
                return False
            self.slabs.append(slab)
            self.locked_bytes += size
            storage = slab.untyped_storage()
            for i, j, off, shape, stride in plan["items"][k]:
                mod, name, is_buf = rows_of[i][j]
                src = _get(mod, name, is_buf).detach()
                dst = torch.empty(0, dtype=src.dtype).set_(storage, off // src.element_size(), shape, stride)
                dst.copy_(src)
                _set(mod, name, is_buf, dst)  # an original in ordinary RAM goes now
                placed[(i, j)] = dst
                self.pinned_bytes += src.numel() * src.element_size()
        return True

    def _enough_ram_to_pin(self, plan: dict) -> bool:
        """Pinned memory cannot be paged out, so pin only when the RAM it takes plus PIN_HEADROOM_GB stays free (on a
        32 GB laptop pinning took free RAM to 0.2 GB, and pinning with RAM nearly full fails). Counts the slabs as
        planned, at their full size: each is new RAM, and the weights already in CPU memory that a slab takes are let
        go once it is filled (weights on the GPU free none), so the most pinning has newly taken at any moment is
        reached just after a slab is allocated."""
        peak = held = 0
        for size, freed in zip(plan["sizes"], plan["cpu"]):
            held += size
            peak = max(peak, held)
            held -= freed
        need = peak + int(PIN_HEADROOM_GB * 2 ** 30)
        free = free_ram()
        if free is None or free >= need:  # (None, cannot tell: pin, with the RuntimeError fallback)
            return True
        log.warning("Block swap: not pinning the %.1f GB of swapped weights (%.1f GB of RAM needed incl. %.0f GB "
                    "headroom, %.1f GB free); they stay in ordinary memory (copies to the GPU are slower)",
                    plan["data"] / 1e9, need / 1e9, PIN_HEADROOM_GB, free / 1e9)
        return False

    @torch.no_grad()
    def _place_rest(self) -> None:
        """Everything but the swapped blocks' frozen weights on the device (adapters, other blocks, embeddings)."""
        swapped = {(id(mod), name) for rows in self.entries.values() for mod, name, _, _ in rows}
        for mod in self.model.modules():
            for name, p in mod.named_parameters(recurse=False):
                if p is not None and (id(mod), name) not in swapped and p.device != self.device:
                    p.data = p.data.to(self.device)
            for name, b in mod.named_buffers(recurse=False):
                if b is not None and (id(mod), name) not in swapped and b.device != self.device:
                    mod._buffers[name] = b.to(self.device)

    @torch.no_grad()
    def reoffload(self) -> None:
        """After something moved the whole model (`model.to(device)`): the swapped blocks' weights back to RAM. The
        copies it lets go were in use (the compute stream already waits for them); prefetched ones stay in `ready`."""
        for i in self.entries:
            self._release(i)
        self._place_rest()
        if self.cuda:
            torch.cuda.empty_cache()

    # ------------------------------------------------------------ streaming
    def _throttle(self) -> None:
        """Let the GPU catch up to within max_inflight swapped blocks before more weights are copied in."""
        while len(self.inflight) > self.max_inflight:
            self.inflight.popleft().synchronize()

    @torch.no_grad()
    def _copy(self, i: int) -> tuple:
        """Block i's weights to the device: (tensors, the event they are copied at or None, the stream whose memory
        they took, or None when that is the side stream or there is none)."""
        rows = self.entries[i]
        if self.cuda:
            self._throttle()
        if not self.prefetch:
            return [cpu.to(self.device, non_blocking=self.cuda) for _, _, _, cpu in rows], None, None
        if i in self.pinned_blocks:
            return self._copy_pinned(rows)
        self.queued = True
        with torch.cuda.stream(self.stream):  # pageable RAM: the side stream's memory (record_stream where used)
            tensors = [cpu.to(self.device, non_blocking=True) for _, _, _, cpu in rows]
            event = torch.cuda.Event()
            event.record(self.stream)
        return tensors, event, None

    def _copy_pinned(self, rows) -> tuple:
        """A block in pinned RAM: its GPU tensors from the compute stream's memory, filled on the side stream once the
        compute stream has passed their allocation (module docstring)."""
        owner = torch.cuda.current_stream(self.device)
        tensors = [torch.empty_like(cpu, device=self.device) for _, _, _, cpu in rows]  # all first: an OOM queues none
        after_alloc = torch.cuda.Event()
        after_alloc.record(owner)
        copied = torch.cuda.Event()
        self.queued = True
        try:
            with torch.cuda.stream(self.stream):
                self._wait_after_alloc(after_alloc)
                for dst, (_, _, _, cpu) in zip(tensors, rows):
                    dst.copy_(cpu, non_blocking=True)
                copied.record(self.stream)
        except BaseException:  # copies already queued must land before their memory goes back to the pool
            try:
                self.stream.synchronize()
            except Exception:  # noqa: BLE001 (after a CUDA error: the copy's own error is the one to report)
                log.warning("Block swap: waiting for the copies queued before an error failed too", exc_info=True)
            raise
        return tensors, copied, owner

    def _wait_after_alloc(self, after_alloc) -> None:
        """The side stream waits until the GPU has passed the copy's allocation on the compute stream: every kernel
        queued before it that still reads the memory's old contents has run."""
        self.stream.wait_event(after_alloc)

    def _wait_unused(self) -> None:
        """The CPU waits until every copy queued on the side stream has landed (the whole stream, not only `ready`).
        Dropped unused, a prefetched copy's memory goes back to the compute stream's pool at once, while the side
        stream may still be writing into it. And a copy in use may not have run yet (the compute stream waits for it,
        the CPU does not) while it still reads the pinned RAM that lora.set_extras_enabled writes norm offsets into
        right after reset(). The side stream's last work is the newest prefetch, so this costs about what waiting for
        the unused copies alone would; reset() runs around renders, not every step. On the CPU, not on a stream:
        reset() is called where the current stream need not be the training one."""
        if self.stream is not None and self.queued:
            self.stream.synchronize()
            self.queued = False

    def _drop_unused(self) -> None:
        """Let the prefetched copies no block has used yet go, safely (_wait_unused first)."""
        self._wait_unused()
        self.ready.clear()

    def _next(self, i: int) -> int | None:
        """The swapped block that runs after block i: the next one up in a forward, down in the recomputation.

        The same block twice in a row is the turn from a forward to its recomputation (or back), so the direction
        turns round; a jump down after going up is a recomputation starting below blocks that kept their activations,
        and a jump down after going down is a new forward starting (the last recomputation stopped above block 0).
        Read as "up" (as this did by i < last alone), those passes copied their second block in without overlap."""
        k = self.indices.index(i)
        if self.last is None or self.last not in self.indices:
            down = False
        else:
            kl = self.indices.index(self.last)
            if k == kl:
                down = not self.down
            elif k == kl - 1:
                down = True
            elif k < kl:
                down = not self.down
            else:
                down = False
        self.down = down
        j = k - 1 if down else k + 1
        return self.indices[j] if 0 <= j < len(self.indices) else None

    def _release(self, i: int) -> None:
        for mod, name, is_buf, cpu in self.entries[i]:  # autograd keeps what a backward still needs
            _set(mod, name, is_buf, cpu)
        self.installed.discard(i)

    def _pre(self, block, args):
        i = block._rz_swap_index
        for j in list(self.installed):  # a recomputation that stopped early never ran its forward hook
            if j != i:
                self._release(j)
        tensors, event, owner = self.ready.pop(i, None) or self._copy(i)
        if event is not None:
            cur = torch.cuda.current_stream(self.device)
            cur.wait_event(event)
            if owner is None or not cur == owner:  # the side stream's memory (pageable RAM), or another stream's
                for t in tensors:
                    t.record_stream(cur)
        for (mod, name, is_buf, _), t in zip(self.entries[i], tensors):
            _set(mod, name, is_buf, t)
        self.installed.add(i)
        nxt = self._next(i)
        self.last = i
        if self.prefetch and nxt is not None and nxt not in self.ready:
            self.ready[nxt] = self._copy(nxt)

    def _post(self, block, args, output):
        self._release(block._rz_swap_index)
        if self.cuda:
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(self.device))
            self.inflight.append(ev)

    def reset(self) -> None:
        """Forget prefetched copies (between a step's passes and a render, so nothing stale is waited on). The CPU
        waits for any still copying in (_drop_unused)."""
        self._drop_unused()
        self.last = None
        self.down = False
        self.inflight.clear()

    def remove(self) -> None:
        for h in self.hooks:
            h.remove()
        self.hooks = []
        self._drop_unused()
