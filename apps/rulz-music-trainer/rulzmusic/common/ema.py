# Copied from rulztrainer 4.129.1 apps/RulzTrainer/rulztrainer/ema.py
"""Weight average (EMA) of the LoRA: saves, samples and probes use the average, training goes on with the raw weights.

At batch size 1 the raw weights lean toward the last few images they saw, so a checkpoint carries the tail of the
shuffle. A running average of the recent steps holds the likeness more steadily. Fizgig measured decay 0.98 against
no average (MiniMax H3, 4-way A/B, 50 epochs, same seed): 61.5% vs 56.5% likeness over the last 10 epochs, with less
than half the spread between epochs; 0.99 smoothed without lifting it and 0.995 lagged the run and finished below off.

The decay here is per image, so the window (about 1 / (1 - decay) images: 50 at 0.98) does not depend on batch size,
gradient accumulation or the number of GPUs: a step of N images applies the product of N per-image decays. Each one
warms up as (1 + n) / (10 + n) over the first images n, and is capped at 1 - 4 / total images, so a short run's average
never spans more than a quarter of it. With one GPU at batch 1 this is Fizgig's update exactly."""
from __future__ import annotations

import concurrent.futures
import contextlib
import logging
import queue
import threading
import weakref

import torch

log = logging.getLogger("rulztrainer")

# Where the average lives (the ema_on_cpu setting: auto | on | off). The fp32 shadow costs 4 bytes per adapter
# parameter on the card. A rank-16 LoRA's shadow is tens of MB and gains nothing from leaving; a LoKr factor 8 on
# Krea 2 has 200M parameters, a 0.8 GB shadow, which Fizgig moved to system memory for about 1 GB less VRAM with the
# same numbers. So "auto" moves it from 256 MiB up, or from 32 MiB up when the run swaps blocks (it is already short
# of VRAM and the extra RAM traffic hides behind the block streaming).
EMA_CPU_MIN_BYTES = 256 * 2**20
EMA_CPU_MIN_BYTES_SWAP = 32 * 2**20
EMA_CPU_MODES = ("auto", "on", "off")


def ema_placement(mode: str, shadow_bytes: float, swaps_blocks: bool = False, cuda: bool = True) -> tuple[bool, str]:
    """(shadow in system memory?, why) for the ema_on_cpu setting. Shared by the trainer and the memory plan
    (runplan), so both decide alike. Weights that are not on a CUDA card have nothing to gain."""
    mode = str(mode or "auto").lower()
    if not cuda:
        return False, "the weights are not on a GPU"
    if mode == "off":
        return False, "ema_on_cpu off"
    if mode == "on":
        return True, "ema_on_cpu on"
    if shadow_bytes >= EMA_CPU_MIN_BYTES:
        return True, f"auto: the average is {shadow_bytes / 2**20:.0f} MiB (from {EMA_CPU_MIN_BYTES >> 20} MiB up)"
    if swaps_blocks and shadow_bytes >= EMA_CPU_MIN_BYTES_SWAP:
        return True, (f"auto: the average is {shadow_bytes / 2**20:.0f} MiB and blocks are swapped "
                      f"(from {EMA_CPU_MIN_BYTES_SWAP >> 20} MiB up)")
    return False, f"auto: the average is only {shadow_bytes / 2**20:.0f} MiB"


def _worker(jobs: "queue.Queue") -> None:
    """Runs the averaging jobs one after another; None ends it. (Takes only the queue, so the EMA can be collected.)

    A job is let go before its result is handed over, so once sync() returns this thread holds nothing of it. A job
    holds the average's tensors (and the update's CUDA events), and PyTorch frees a tensor with the GIL released. Kept
    until the next wake-up, the last job was freed here after the run, once the EMA itself was gone (its finalizer
    woke the thread) and the job held the tensors' last references: if Python began shutting down meanwhile, it ended
    the thread inside that free, and the C++ runtime aborted the process after the run had finished and saved
    ("terminate called without an active exception", exit -6; gdb on a rented RTX 5090, 2026-12-18, named this job).
    LoraEMA.close() ends the thread before the process exits, for an update still in flight."""
    while True:
        item = jobs.get()
        if item is None:
            return
        fut, fn = item
        item = None
        ran, result, error = fut.set_running_or_notify_cancel(), None, None
        if ran:
            try:
                result = fn()
            except BaseException as e:  # noqa: BLE001  (handed to whoever calls sync())
                error = e
        fn = None  # the job and what it holds go before sync() can return (see above)
        if ran:
            if error is not None:
                fut.set_exception(error)
            else:
                fut.set_result(result)
        fut = error = None


class LoraEMA:
    """An fp32 shadow of every LoRA weight, on that weight's device, or (on_cpu) in system memory.

    on_cpu: each update copies the weights into pinned CPU buffers without waiting (non_blocking), records a CUDA
    event, and one background thread waits for it and does shadow.lerp_ on the CPU while the next step trains. The
    `shadow` property waits for that job first, so everything that reads or writes the average (saves, probes, Hull's
    rebalance, Keel's pull, races, the state) sees the finished one, and a failure in the thread is raised there."""

    def __init__(self, injected: dict, decay: float, total_images: int = 0, on_cpu: bool = False):
        if not 0.0 < decay < 1.0:
            raise ValueError(f"EMA decay must be in (0, 1), got {decay}")
        self.decay = float(decay)
        self.total_images = int(total_images)
        self.keys = [f"{name}.{part}" for name, m in injected.items() for part in m.adapter_params()]
        self.params = [p for m in injected.values() for p in m.adapter_params().values()]
        self.on_cpu = bool(on_cpu)
        self._shadow: list[torch.Tensor] = []
        self._stage: list[torch.Tensor] | None = None  # pinned copies of the weights the job reads (on_cpu)
        self._pinned = True
        self._pending: concurrent.futures.Future | None = None
        self._jobs: "queue.Queue | None" = None
        self._thread: threading.Thread | None = None
        self._finalizer: weakref.finalize | None = None
        self.images = 0  # images averaged in so far
        self.updates = 0  # optimizer steps averaged in so far
        self._depth = 0  # applied() nesting
        self.reset()

    @property
    def shadow(self) -> list[torch.Tensor]:
        """The average, once the update in flight (on_cpu) has finished."""
        self.sync()
        return self._shadow

    @shadow.setter
    def shadow(self, value: list[torch.Tensor]) -> None:
        self.sync()
        self._shadow = value

    def sync(self) -> None:
        """Wait for the background update (a no-op off the CPU path); raises what it raised."""
        fut = self._pending
        if fut is not None:
            fut.result()  # re-raises, and keeps doing so: a failed average is not silently carried on
            self._pending = None

    def _make_stage(self) -> list[torch.Tensor]:
        if any(p.is_cuda for p in self.params):
            try:
                return [torch.empty(p.shape, dtype=p.dtype, device="cpu", pin_memory=True) for p in self.params]
            except RuntimeError:  # no pinned memory left: pageable works, just with a blocking copy
                log.warning("Weight average in system memory: no pinned memory left, copying from the GPU "
                            "without overlap (slower)")
        self._pinned = False
        return [torch.empty(p.shape, dtype=p.dtype, device="cpu") for p in self.params]

    def image_decay(self, n: int) -> float:
        """Decay applied for the image after n images: warm-up, then the configured decay, capped for short runs."""
        d = min(self.decay, (1.0 + n) / (10.0 + n))
        if self.total_images > 0:
            d = min(d, max(0.0, 1.0 - 4.0 / self.total_images))
        return d

    def step_decay(self, images: int) -> float:
        d = 1.0
        for j in range(images):
            d *= self.image_decay(self.images + j)
        return d

    def steady_step_decay(self, images: int) -> float:
        """The decay of a step of `images` images once the warm-up is over."""
        return self.image_decay(10**9) ** max(1, int(images))

    @torch.no_grad()
    def update(self, images: int = 1) -> float:
        """Average in the current weights after an optimizer step over `images` images; returns that step's decay."""
        if self._depth:
            raise RuntimeError("EMA update while the average is applied to the weights")
        d = self.step_decay(max(1, int(images)))
        if self.on_cpu:
            self._update_on_cpu(1.0 - d)
        else:
            torch._foreach_lerp_(self._shadow, [p.detach() for p in self.params], 1.0 - d)
        self.images += max(1, int(images))
        self.updates += 1
        return d

    def _update_on_cpu(self, weight: float) -> None:
        self.sync()  # the buffers below are the last job's input: it must be done with them
        if self._stage is None:
            self._stage = self._make_stage()
        events = []
        for p, buf in zip(self.params, self._stage):
            buf.copy_(p.detach(), non_blocking=self._pinned)
        if self._pinned:  # one event per card the weights are on (a split model has several)
            for dev in {p.device for p in self.params if p.is_cuda}:
                ev = torch.cuda.Event()
                ev.record(torch.cuda.current_stream(dev))
                events.append(ev)
        shadow, stage = self._shadow, self._stage

        def job():
            for ev in events:
                ev.synchronize()
            src = [b if b.dtype == torch.float32 else b.float() for b in stage]  # the GPU path lerps in fp32
            torch._foreach_lerp_(shadow, src, weight)

        if self._jobs is None:
            self._jobs = queue.Queue()
            self._thread = threading.Thread(target=_worker, args=(self._jobs,), name="ema-cpu", daemon=True)
            self._thread.start()
            self._finalizer = weakref.finalize(self, self._jobs.put, None)
        fut = concurrent.futures.Future()
        self._jobs.put((fut, job))
        self._pending = fut

    def close(self, timeout: float = 30.0) -> bool:
        """End the background thread (on_cpu) and wait for it, after the update in flight: at the end of a run, so
        the thread is not still alive while Python shuts down. A failed update stays for `shadow` / sync() to raise;
        a later update starts a new thread. Returns False when the thread did not end within `timeout` seconds."""
        jobs, thread, fin = self._jobs, self._thread, self._finalizer
        self._jobs = self._thread = self._finalizer = None
        if jobs is None:
            return True
        if fin is not None:
            fin.detach()
        jobs.put(None)  # (after any queued job: the worker runs them in order)
        if thread is None:
            return True
        thread.join(timeout)
        return not thread.is_alive()

    @property
    def applied_now(self) -> bool:
        return self._depth > 0

    @contextlib.contextmanager
    def applied(self):
        """The average in the LoRA weights for the duration (raw weights kept on the CPU and put back afterwards, also
        after an error). In-place copies, so the optimizer state and compiled graphs keep pointing at the same
        tensors. Nested use is a no-op."""
        if self._depth:
            self._depth += 1
            try:
                yield
            finally:
                self._depth -= 1
            return
        shadow = self.shadow  # (waits for the update in flight)
        with torch.no_grad():
            backup = [p.detach().to("cpu", copy=True) for p in self.params]
            for p, s in zip(self.params, shadow):
                p.copy_(s)
        self._depth = 1
        try:
            yield
        finally:
            with torch.no_grad():
                for p, b in zip(self.params, backup):
                    p.copy_(b)
            self._depth = 0

    @torch.no_grad()
    def reset(self) -> None:
        """Start the average over from the current weights."""
        self.sync()
        self._shadow = [p.detach().to("cpu" if self.on_cpu else p.device, torch.float32, copy=True)
                        for p in self.params]
        self.images = self.updates = 0

    def state_dict(self) -> dict:
        return {"decay": self.decay, "images": self.images, "updates": self.updates,
                "shadow": {k: s.detach().to("cpu", copy=True) for k, s in zip(self.keys, self.shadow)}}

    @torch.no_grad()
    def load_state_dict(self, sd: dict) -> None:
        saved = sd.get("shadow", {})
        if set(saved) != set(self.keys):
            raise ValueError("The saved weight average has other LoRA modules than this model")
        for k, s in zip(self.keys, self.shadow):  # (waits for the update in flight)
            s.copy_(saved[k].to(s.device, s.dtype))
        self.images, self.updates = int(sd.get("images", 0)), int(sd.get("updates", 0))

    def nbytes(self) -> int:
        return sum(s.numel() * s.element_size() for s in self._shadow)  # (the sizes do not change: no wait)
