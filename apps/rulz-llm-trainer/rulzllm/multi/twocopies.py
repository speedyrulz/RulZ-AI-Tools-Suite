"""Two copies (M3 contract section 2): a whole model copy on each of two cards, every optimizer step's samples shared
between them by measured speed, the replica's LoRA gradients added onto the primary's.

    shares, probed = balancer.assign(lengths)               # whole samples per card, by predicted time
    pool = CardPool(devices, is_oom=train.is_oom)           # one worker thread per card, the serial-pass rule
    outcomes = pool.run("grad", [CardJob(card, fn, keys), ...])   # every job finishes before an error surfaces
    reduce_grads_sum(primary_lora, [replica_lora])          # ADDED onto the primary (never averaged), then cleared
    copy_lora(primary_lora, replica_lora)                   # after AdamW: the replica trains on the new factors
    balancer.took(samples per card); balancer.observe(card, tokens, seconds); balancer.update(step)

The gradient contract (M0 contract section 3, proven in spikes/twocopies): N = the trained tokens of every sample of
the step on every card, counted before any forward; each card backpropagates its summed loss / N; the replica's
gradients are summed onto the primary's. The primary's gradient is then the one a single card gets for the whole
step, however the samples were shared. Clip, AdamW and the schedule run on the primary only.

Serial passes (contract section 0): Triton JIT-compiles kernels on first use (Liger, the int8 kernels, fla) and may
autotune them, and neither is known to be thread-safe. So a card's pass runs alone (the other card waits) the first
time that card runs a pass of a kind ("grad": forward + backward; "nograd": held-out loss), and whenever its samples
bring a token-count shape class that card has not run in that kind yet (pass_keys, for every row count the kernels
see: the sample length, the MLP tiles, the loss head's trained rows). A plain @triton.jit kernel compiles once per
specialization class of its integer arguments, not per size: whether the value is 1 and whether it is divisible by 16
(shape_key's coarse class, the default). Kernels that AUTOTUNE by length need the fine key, the exact count: every new
sample length runs alone once. Their tuning keys are not all power-of-two buckets (flash-linear-attention's L2-norm
kernels key on ceil(tokens x heads / 65536)), so nothing coarser is safe. They run in linear-attention (Gated DeltaNet)
layers (fla), and the int8 gradient kernel when int8_backward is not "bf16" (autotunes_by_length tells from the loaded
model). Triton keeps
compiled kernels per device, so shapes are remembered per card: a superset of "per process". The rule applies to a
card's whole share of a step (its job), not to single samples.

Per-card state is kept by position in gpus.devices (0 = the primary), never keyed by torch.device: tests run two
"cards" that are both the CPU.
"""
from __future__ import annotations

import collections
import logging
import queue
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable

import torch

log = logging.getLogger("rulzllm")

KINDS = ("grad", "nograd")

# the balancer (contract section 2.6)
WINDOW = 12  # a card's speed: tokens / seconds over its last 12 timed steps
READY_AFTER = 3  # speeds are first decided once every card has this many timed steps
REFRESH_EVERY = 25  # then recomputed every 25 steps
HYSTERESIS = 0.05  # changed only when a card's speed moved more than 5% against the speeds in use
MAX_RATIO = 4.0  # the fastest card is never given more than 4 x the slowest one's speed
PROBE_WAIT_MAX = 400  # a card left without samples is timed again after REFRESH_EVERY steps, then after 2 x that ...


# ------------------------------------------------------------------------------------------------ sharing a step
def assign_by_tokens(lengths: list[int], speeds: list[float]) -> list[list[int]]:
    """Indices of `lengths` (each sample's token count) for each card: whole samples only, a card may get none.
    Greedy longest-first: each sample goes to the card that would finish it first, (load + tokens) / speed; ties to
    the lower sample index and the lower card number, so the result is deterministic. Each card's list is sorted.

    Bound (m cards, T tokens in all, t_max the longest sample): the slowest card's time F <= (T + (m - 1) t_max) /
    sum(speeds), while the best possible is at least max(T / sum(speeds), t_max / max(speeds)); one huge sample lands
    alone on the fastest card (the M0 spike's proof and tests)."""
    if not speeds or any(not (float(s) > 0) for s in speeds):
        raise ValueError("speeds must be positive, one per card")
    n = len(speeds)
    order = sorted(range(len(lengths)), key=lambda i: (-int(lengths[i]), i))
    loads = [0.0] * n
    out: list[list[int]] = [[] for _ in range(n)]
    for i in order:
        c = min(range(n), key=lambda k: ((loads[k] + int(lengths[i])) / float(speeds[k]), k))
        loads[c] += int(lengths[i])
        out[c].append(i)
    for lst in out:
        lst.sort()
    return out


def predicted_seconds(lengths: list[int], shares: list[list[int]], speeds: list[float]) -> list[float]:
    """Each card's predicted seconds for its share: its tokens / its speed (tokens per second)."""
    return [sum(int(lengths[i]) for i in idx) / float(s) for idx, s in zip(shares, speeds)]


# ------------------------------------------------------------------------------------------------ gradients
@torch.no_grad()
def reduce_grads_sum(primary, replicas: Iterable) -> None:
    """Add every replica LoraSet's gradients onto the primary LoraSet's (no division: each card already divided by
    the step-wide N) and clear the replica's. The adapters must match module for module, in the same order."""
    own = primary.named_parameters()
    names = [n for n, _ in own]
    for rep in replicas:
        theirs = rep.named_parameters()
        if [n for n, _ in theirs] != names:
            raise ValueError("the replica's LoRA adapters differ from the primary's")
        for (_, p), (_, r) in zip(own, theirs):
            if r.grad is None:
                continue
            g = r.grad.to(p.device)
            if p.grad is None:
                p.grad = g  # (on one device this is the replica's own tensor, which the replica lets go below)
            else:
                p.grad.add_(g)
            r.grad = None


@torch.no_grad()
def copy_lora(src, dst) -> None:
    """The factors of LoraSet `src` into LoraSet `dst` in place (the same Parameters stay, so nothing built on them
    breaks): after AdamW the replica trains on the primary's new factors."""
    a, b = src.named_parameters(), dst.named_parameters()
    if [n for n, _ in a] != [n for n, _ in b]:
        raise ValueError("the replica's LoRA adapters differ from the primary's")
    for (_, p), (_, q) in zip(a, b):
        q.copy_(p)


# ------------------------------------------------------------------------------------------------ serial passes
def shape_key(m: int, fine: bool = False) -> tuple:
    """What a Triton kernel launched over `m` rows is compiled for: the specialization class of an integer argument,
    (m == 1, m % 16 == 0) (a plain @triton.jit kernel compiles once per class, not per size). `fine`: the exact count,
    (m,), for kernels that autotune by length: their tuning keys (the int8 gradient kernel's power-of-two M_KEY,
    flash-linear-attention's ceil(tokens x heads / 65536)) can change inside any coarser bucket."""
    m = int(m)
    if fine:
        return (m,)
    return (m == 1, m % 16 == 0)


def pass_keys(n_tokens: int, n_trained: int, tile: int = 0, *, fine: bool = False) -> frozenset:
    """The token-count shapes one sample's pass brings: its length (attention and every projection), the MLP's slices
    with memory.tile_mlp (`tile` tokens and the remainder), and the loss head's rows (the trained tokens); each as
    shape_key's class (`fine`: the exact count)."""
    n_tokens, tile = int(n_tokens), int(tile or 0)
    keys = {("tokens", *shape_key(n_tokens, fine)), ("rows", *shape_key(n_trained, fine))}
    if tile > 0 and n_tokens > tile:
        keys.add(("tokens", *shape_key(tile, fine)))
        if n_tokens % tile:
            keys.add(("tokens", *shape_key(n_tokens % tile, fine)))
    return frozenset(keys)


def samples_keys(samples, tile: int = 0, *, fine: bool = False) -> frozenset:
    """pass_keys over every sample of a card's share."""
    out: set = set()
    for s in samples:
        out |= pass_keys(len(s.input_ids), int(s.n_trained), tile, fine=fine)
    return frozenset(out)


def autotunes_by_length(model) -> str | None:
    """Why `model`'s step runs Triton kernels that autotune by token count (the serial-pass rule then keys every
    exact length), or None (the coarse classes do): linear-attention layers (Qwen3.5 / 3.6 Gated DeltaNet:
    flash-linear-attention's autotuned kernels), or a quantized Linear with an int8 backward other than "bf16" (the
    int8 gradient kernel autotunes per bucket)."""
    if model is None:
        return None
    config = getattr(model, "config", None)
    tc = config.get_text_config() if hasattr(config, "get_text_config") else config
    linear = "linear_attention" in (getattr(tc, "layer_types", None) or [])
    int8 = None
    for m in model.modules():
        name = type(m).__name__
        if "GatedDeltaNet" in name or "LinearAttention" in name:
            linear = True
        backward = getattr(m, "int8_backward", None)
        if isinstance(backward, str) and backward != "bf16" and getattr(m, "int8_matmul", True):
            int8 = backward
    if linear:
        return "linear-attention layers"
    if int8:
        return f"int8_backward {int8}"
    return None


@dataclass
class CardJob:
    """One card's share of a pass: `fn()` runs in that card's worker thread; `keys` are its shapes (samples_keys)."""
    card: int
    fn: Callable[[], Any]
    keys: frozenset = frozenset()


@dataclass
class PassOutcome:
    """What one card's job gave: `result` (fn's return value), or `oom` (the first line of an out-of-memory error;
    the exception itself is not kept: its traceback would hold the failed pass's tensors and nothing could be freed),
    or `error` (any other exception, raised by the caller once every card is done). `alone`: the job ran alone by the
    serial-pass rule (its time includes compiling: not a speed measurement). `ran` False: not started, because a
    job that ran before it failed."""
    card: int
    result: Any = None
    oom: str | None = None
    error: BaseException | None = None
    alone: bool = False
    ran: bool = True

    @property
    def ok(self) -> bool:
        return self.ran and self.oom is None and self.error is None


def _first_line(e: BaseException, limit: int = 300) -> str:
    return (str(e).strip().splitlines() or [type(e).__name__])[0][:limit]


class CardStartError(RuntimeError):
    """A card's worker thread could not start (its CUDA device could not be made current) or is gone: every job sent
    to that card comes back with this error, so the run fails with the reason instead of waiting forever."""


class CardPool:
    """One daemon worker thread per card, each with its card as the current CUDA device (set once), running the jobs
    of `run()`; the serial-pass rule (module docstring) decides which jobs run alone first, the rest run together.
    Grad mode is set per job (it is per thread in torch). The caller's thread waits in short slices, so a Ctrl+C
    reaches it; the workers are daemons, so an abort does not wait for a pass under way. A worker that could not set
    its card answers every job with CardStartError; a worker thread that died does too (checked while waiting).
    `last_wall`: the wall-clock seconds of the last run() from its first job's start to its last job's end (with
    passes run alone, one after the other: the sum of them), from which a card's wait is reckoned."""

    def __init__(self, devices, *, is_oom: Callable[[BaseException], bool] | None = None, wait_slice: float = 0.25):
        self.devices = [torch.device(d) for d in devices]
        self.is_oom = is_oom or (lambda e: isinstance(e, torch.OutOfMemoryError))
        self.wait_slice = float(wait_slice)
        self.seen: set[tuple] = set()  # (card, kind) and (card, kind, key) after a pass that completed
        self.history: collections.deque = collections.deque(maxlen=256)  # (card, kind, alone) per completed pass
        self.last_wall: float = 0.0
        self._start_errors: list[BaseException | None] = [None] * len(self.devices)
        self._queues: list[queue.SimpleQueue] = [queue.SimpleQueue() for _ in self.devices]
        self._threads = [threading.Thread(target=self._worker, args=(k,), name=f"rulzllm-card{k}", daemon=True)
                         for k in range(len(self.devices))]
        for t in self._threads:
            t.start()

    def _worker(self, k: int) -> None:
        dev = self.devices[k]
        start_error: BaseException | None = None
        if dev.type == "cuda":
            try:
                torch.cuda.set_device(dev)
            except BaseException as e:  # noqa: BLE001  (every job of this card reports it: see CardStartError)
                start_error = CardStartError(f"card {k} ({dev}): its worker thread could not make it the current CUDA "
                                             f"device ({type(e).__name__}: {_first_line(e)})")
                self._start_errors[k] = start_error
        q = self._queues[k]
        while True:
            call = q.get()
            if call is None:
                return
            call(start_error)

    def needs_alone(self, card: int, kind: str, keys: Iterable = ()) -> bool:
        """True when `card`'s job of `kind` must run alone: the card's first pass of that kind, or a shape it has not
        run in that kind yet."""
        if (card, kind) not in self.seen:
            return True
        return any((card, kind, k) not in self.seen for k in keys)

    def _mark(self, card: int, kind: str, keys: Iterable) -> None:
        self.seen.add((card, kind))
        self.seen.update((card, kind, k) for k in keys)

    def _submit(self, job: CardJob, kind: str, alone: bool) -> tuple[PassOutcome, threading.Event]:
        out = PassOutcome(job.card, alone=alone)
        done = threading.Event()
        oom = self.is_oom

        def call(start_error: BaseException | None = None):
            try:
                if start_error is not None:
                    out.error = start_error
                    return
                with torch.set_grad_enabled(kind == "grad"):
                    out.result = job.fn()
            except BaseException as e:  # noqa: BLE001  (sorted here; the caller raises a real error)
                if isinstance(e, Exception) and oom(e):
                    out.oom = _first_line(e)
                else:
                    out.error = e
            finally:
                done.set()

        self._queues[job.card].put(call)
        return out, done

    def _wait(self, handles: list[tuple[PassOutcome, threading.Event]]) -> list[PassOutcome]:
        for out, done in handles:
            while not done.wait(self.wait_slice):  # (in slices: a Ctrl+C's handler runs in this thread meanwhile)
                if not self._threads[out.card].is_alive() and not done.is_set():
                    out.error = self._start_errors[out.card] or CardStartError(
                        f"card {out.card} ({self.devices[out.card]}): its worker thread has ended")
                    break
        return [out for out, _ in handles]

    def run(self, kind: str, jobs: list[CardJob]) -> list[PassOutcome]:
        """Run every job (one per card) on its card's thread: first the ones that must run alone, one at a time, then
        the rest together. Returns one PassOutcome per job, in the order given, once every started job is done.
        After a failed job nothing new is started (the step runs again anyway)."""
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
        cards = [j.card for j in jobs]
        if len(set(cards)) != len(cards) or any(not 0 <= c < len(self.devices) for c in cards):
            raise ValueError(f"one job per card of {len(self.devices)}, got cards {cards}")
        alone = [j for j in jobs if self.needs_alone(j.card, kind, j.keys)]
        rest = [j for j in jobs if all(j is not a for a in alone)]
        got: dict[int, PassOutcome] = {}
        failed = False
        t0 = time.perf_counter()
        for j in alone:
            out = self._wait([self._submit(j, kind, alone=True)])[0]
            got[j.card] = out
            if not out.ok:
                failed = True
                break
        if not failed and rest:
            for out in self._wait([self._submit(j, kind, alone=False) for j in rest]):
                got[out.card] = out
        self.last_wall = time.perf_counter() - t0
        outcomes = [got.get(j.card) or PassOutcome(j.card, ran=False) for j in jobs]
        for j, out in zip(jobs, outcomes):
            if out.ok:
                self._mark(j.card, kind, j.keys)
                self.history.append((j.card, kind, out.alone))
        return outcomes

    def close(self) -> None:
        for q in self._queues:
            q.put(None)


# ------------------------------------------------------------------------------------------------ the balancer
class Balancer:
    """Each card's speed (tokens per second) for assign_by_tokens (contract section 2.6).

    Speeds start equal. A card's measured speed = the input tokens of its last WINDOW timed steps / their seconds
    (from its first sample's start to its last sample's end; the trainer leaves out the run's first step, a step that
    ran again after an out-of-memory error and a card's pass that ran alone by the serial-pass rule, since compiling
    is not training speed). Once every card has READY_AFTER timed steps the speeds are recomputed, then every
    REFRESH_EVERY steps; they change only when a card's speed moved more than HYSTERESIS against the speeds in use,
    measured relative to the other cards (its speed / the others' mean speed, now against then): a slow-down of both
    cards alike moves no share and is not a change, and from equal speeds the first change comes when the two cards
    differ by more than 5%. The fastest card is never given more than MAX_RATIO x the slowest one's speed. `even`
    keeps equal speeds (and still measures, for the status and the predicted seconds).

    With few samples a step the speeds in use can leave a card without any (two equal samples, a card under half as
    fast): it is then never timed again, so a card that was slow for a moment would stay out for the rest of the run.
    After REFRESH_EVERY such steps the card is probed: `assign` hands it the step's shortest sample, one step at a
    time. A first timing no faster than the speeds in use ends the probe; a faster one goes on to READY_AFTER timings
    and the speeds are recomputed at once. Every probe in a row doubles the wait for the next one (PROBE_WAIT_MAX at
    most), so a card that really is slow costs a step now and then. The trainer calls `give_up` when the card runs out
    of memory in a probe."""

    def __init__(self, n: int, mode: str = "auto", *, window: int = WINDOW, ready_after: int = READY_AFTER,
                 every: int = REFRESH_EVERY, hysteresis: float = HYSTERESIS, max_ratio: float = MAX_RATIO):
        if mode not in ("auto", "even"):
            raise ValueError(f"balance must be auto or even, got {mode!r}")
        self.n, self.mode = int(n), mode
        self.ready_after, self.every = int(ready_after), int(every)
        self.hysteresis, self.max_ratio = float(hysteresis), float(max_ratio)
        self.timings: list[collections.deque] = [collections.deque(maxlen=int(window)) for _ in range(self.n)]
        self.in_use: list[float] | None = None  # tokens/s per card once decided; None = equal
        self.checked_at: int | None = None  # step of the last recomputation
        self.decided_at: int | None = None  # step at which the speeds in use were set
        self.idle = [0] * self.n  # steps in a row the speeds in use left the card without a sample
        self.wait = [self.every] * self.n  # that many of them start a probe
        self.tries = [0] * self.n  # steps of the probe under way
        self.before: list[list] = [[] for _ in range(self.n)]  # the timings a probe set aside

    def probing(self, card: int) -> bool:
        return self.idle[card] >= self.wait[card]

    def assign(self, lengths: list[int]) -> tuple[list[list[int]], list[int]]:
        """(assign_by_tokens on the speeds in use, the cards that have their sample only because they are probed)."""
        shares, probed = assign_by_tokens(lengths, self.speeds()), []
        for k in range(self.n):
            if not self.probing(k) or shares[k]:
                continue
            donor = max(range(self.n), key=lambda c: len(shares[c]))
            if len(shares[donor]) > 1:
                i = min(shares[donor], key=lambda j: (int(lengths[j]), j))
                shares[donor].remove(i)
                shares[k].append(i)
                probed.append(k)
        return shares, probed

    def took(self, samples: list[int]) -> None:
        """How many samples each card had in the step just run (before its timings are observed)."""
        if sum(samples) < self.n:  # too few for every card: says nothing about the speeds
            return
        for k, count in enumerate(samples):
            if self.probing(k):
                self.tries[k] += 1 if count else 0
            elif count:
                self.idle[k], self.wait[k] = 0, self.every
            else:
                self.idle[k] += 1
                if self.probing(k):
                    self.before[k] = list(self.timings[k])
                    self.timings[k].clear()  # the probe measures anew

    def give_up(self, card: int, wait: int | None = None) -> None:
        """End `card`'s probe; the next one comes after `wait` steps without samples (twice the last wait). The card
        keeps READY_AFTER timings (the probe's, else those from before it), or `update` would not see the other cards
        slow down until the next probe."""
        mine = self.timings[card]
        if not mine:
            mine.extend(self.before[card])
        while mine and len(mine) < self.ready_after:
            mine.append(mine[-1])
        self.idle[card] = self.tries[card] = 0
        self.wait[card] = max(self.every, min(wait or 2 * self.wait[card], PROBE_WAIT_MAX))

    def _end_probes(self) -> bool:
        """End the probes that have their answer (or got no timing: passes that ran alone are not timed); True when
        one says its card has become faster, so that the speeds are due."""
        due = False
        for k in range(self.n):
            if not self.tries[k]:
                continue
            m = self.measured()
            faster = None in m or (self.relative(m)[k] > self.relative(self.speeds())[k] * (1.0 + self.hysteresis))
            enough = self.timed(k) >= self.ready_after
            if enough or (self.timed(k) and not faster) or self.tries[k] >= 2 * self.ready_after:
                due = due or (enough and faster)
                self.give_up(k)
        return due

    def observe(self, card: int, tokens: int, seconds: float) -> None:
        """One timed step of `card`: its input tokens and its seconds."""
        if tokens > 0 and seconds > 0:
            self.timings[card].append((int(tokens), float(seconds)))

    def timed(self, card: int) -> int:
        return len(self.timings[card])

    def ready(self) -> bool:
        return all(len(t) >= self.ready_after for t in self.timings)

    def measured(self) -> list[float | None]:
        """Each card's tokens/s over its window (None before its first timed step)."""
        out: list[float | None] = []
        for t in self.timings:
            secs = sum(s for _, s in t)
            out.append(sum(k for k, _ in t) / secs if t and secs > 0 else None)
        return out

    def capped(self, speeds: list[float]) -> list[float]:
        top = max(speeds)
        return [max(float(s), top / self.max_ratio) for s in speeds]

    def speeds(self) -> list[float]:
        """The speeds assign_by_tokens uses now (equal ones until decided)."""
        return list(self.in_use) if self.in_use is not None else [1.0] * self.n

    def shares(self) -> list[float]:
        """Each card's share of the tokens by the speeds in use."""
        sp = self.speeds()
        return [s / sum(sp) for s in sp]

    def update(self, step: int) -> bool:
        """After step `step`: recompute when due (module docstring); True when the speeds in use changed."""
        due = self._end_probes()
        if not self.ready():
            return False
        if not due and self.checked_at is not None and step - self.checked_at < self.every:
            return False
        self.checked_at = int(step)
        if self.mode == "even":
            return False
        new = self.capped([float(s) for s in self.measured()])
        now, then = self.relative(new), self.relative(self.speeds())
        if not any(abs(m / c - 1.0) > self.hysteresis for m, c in zip(now, then)):
            return False
        self.in_use = new
        self.decided_at = int(step)
        return True

    @staticmethod
    def relative(speeds: list[float]) -> list[float]:
        """Each card's speed / the mean speed of the other cards (1.0 for a single card)."""
        n = len(speeds)
        if n < 2:
            return [1.0] * n
        total = sum(speeds)
        return [s / ((total - s) / (n - 1)) for s in speeds]

    def predict(self, tokens: list[int]) -> list[float | None]:
        """Each card's predicted seconds for `tokens` from its measured speed (None before it has one)."""
        return [t / s if s else None for t, s in zip(tokens, self.measured())]

    def state(self) -> dict:
        """What a checkpoint records (and status.json `balance` shows, with the shares)."""
        return {"mode": self.mode, "speeds": None if self.in_use is None else [round(s, 1) for s in self.in_use],
                "decided_at": self.decided_at, "checked_at": self.checked_at}

    def status(self) -> dict:
        m = self.measured()
        return {**self.state(), "shares": [round(s, 4) for s in self.shares()],
                "measured": [None if s is None else round(s, 1) for s in m],
                "timed": [self.timed(k) for k in range(self.n)]}

    def restore(self, saved: dict | None) -> bool:
        """Take the speeds in use from a checkpoint's record (same cards and balance mode); True when taken. The
        timing windows start empty."""
        if not saved or saved.get("mode") != self.mode or self.mode == "even":
            return False
        sp = saved.get("speeds")
        if sp is not None and (len(sp) != self.n or any(not (float(s) > 0) for s in sp)):
            return False
        self.in_use = None if sp is None else [float(s) for s in sp]
        self.decided_at = saved.get("decided_at")
        self.checked_at = saved.get("checked_at")
        return True
