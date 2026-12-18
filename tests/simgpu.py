"""CPU-only fake torch.cuda: cards, memory accounting, OOM counters, devices and streams, after Fizgig (Apache 2.0).

Only explicit allocate/free calls consume simulated memory; tensors are not simulated (nothing is moved to a card).
Sizes supplied to allocate/free are bytes; card sizes are GiB. A card is (name, gb) or (name, gb, (major, minor)).
current_device follows set_device() and the device() context manager. Streams and events are inert objects that
remember their device. Each card has one default stream; current_stream() is it, or the stream a torch.cuda.stream()
block made current. While use() is active, event records, stream waits and synchronizations are appended in order to
SimGPU.log: ("record", event, stream), ("wait_event", stream, event), ("synchronize", event) and
("stream_synchronize", stream).
"""
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch

GIB = 2 ** 30

_active = None  # the SimGPU whose use() is running: its log gets the stream and event calls


def _note(*entry):
    if _active is not None:
        _active.log.append(entry)


class SimEvent:
    def __init__(self, enable_timing=False, blocking=False, interprocess=False):
        self.recorded_on = None

    def record(self, stream=None):
        self.recorded_on = stream
        _note("record", self, stream)

    def wait(self, stream=None):
        pass

    def synchronize(self):
        _note("synchronize", self)

    def query(self):
        return True

    def elapsed_time(self, other):
        return 0.0


class SimStream:
    def __init__(self, device=None, priority=0):
        # a bare index means a CUDA card; torch.device(1) asks for the current accelerator, which a CPU-only torch lacks
        if isinstance(device, int):
            device = torch.device("cuda", device)
        self.device = torch.device(device) if device is not None else None

    def synchronize(self):
        _note("stream_synchronize", self)

    def query(self):
        return True

    def wait_event(self, event):
        _note("wait_event", self, event)

    def wait_stream(self, stream):
        pass

    def record_event(self, event=None):
        event = event or SimEvent()
        event.record(self)
        return event


class SimGPU:
    def __init__(self, cards):
        self.cards = []
        for i, spec in enumerate(cards):
            name, gb, *rest = spec
            major, minor = rest[0] if rest else (8, 9)
            # pci_* let renderhelper.list_gpus match a card to its nvidia-smi line (bus 01, 02, ...)
            self.cards.append(SimpleNamespace(name=name, total_memory=int(gb * GIB), allocated=0, peak=0, ooms=0,
                                              major=major, minor=minor, multi_processor_count=60 + 4 * i,
                                              pci_domain_id=0, pci_bus_id=i + 1, pci_device_id=0))
        if not self.cards or any(c.total_memory <= 0 for c in self.cards):
            raise ValueError("at least one positive-size card is required")
        self.current = 0
        self.default_streams = [SimStream(i) for i in range(len(self.cards))]
        self.current_streams = list(self.default_streams)  # per card: the stream current_stream() answers
        self.log = []

    def index(self, device=None):
        if device is None:
            return self.current
        if isinstance(device, int):
            index = device
        else:
            dev = torch.device(device)
            if dev.type != "cuda":
                raise ValueError("expected a CUDA device")
            index = dev.index if dev.index is not None else self.current
        if not 0 <= index < len(self.cards):
            raise ValueError(f"invalid CUDA device {index}")
        return index

    def card(self, device=None):
        return self.cards[self.index(device)]

    def allocate(self, size, device=None):
        c = self.card(device)
        if size < 0:
            raise ValueError("negative allocation")
        if c.allocated + size > c.total_memory:
            c.ooms += 1
            raise torch.cuda.OutOfMemoryError(f"CUDA out of memory on {device or f'cuda:{self.current}'}")
        c.allocated += size
        c.peak = max(c.peak, c.allocated)

    def free(self, size, device=None):
        c = self.card(device)
        if size < 0 or size > c.allocated:
            raise ValueError("invalid free")
        c.allocated -= size

    def reset_peak(self, device=None):
        c = self.card(device)
        c.peak = c.allocated

    def set_device(self, device):
        self.current = self.index(device)

    @contextmanager
    def device_ctx(self, device):
        """torch.cuda.device(device): make it current inside the block, restore the previous one after."""
        before = self.current
        self.set_device(device)
        try:
            yield
        finally:
            self.current = before

    @contextmanager
    def use(self):
        """Patch CUDA queries and no-op cache/synchronization; restore them on exit."""
        global _active

        @contextmanager
        def stream_ctx(stream=None):
            """torch.cuda.stream(stream): its card and the stream itself current inside the block."""
            if stream is None:
                with self.device_ctx(self.current):
                    yield
                return
            index = self.index(stream.device) if stream.device is not None else self.current
            before = self.current_streams[index]
            self.current_streams[index] = stream
            try:
                with self.device_ctx(index):
                    yield
            finally:
                self.current_streams[index] = before

        methods = {
            "is_available": lambda: True,
            "device_count": lambda: len(self.cards),
            "current_device": lambda: self.current,
            "set_device": self.set_device,
            "device": self.device_ctx,
            "get_device_name": lambda device=None: self.card(device).name,
            "get_device_capability": lambda device=None: (self.card(device).major, self.card(device).minor),
            "get_device_properties": self.card,
            "mem_get_info": lambda device=None: (self.card(device).total_memory - self.card(device).allocated,
                                                   self.card(device).total_memory),
            "memory_allocated": lambda device=None: self.card(device).allocated,
            "memory_reserved": lambda device=None: self.card(device).allocated,
            "max_memory_allocated": lambda device=None: self.card(device).peak,
            "max_memory_reserved": lambda device=None: self.card(device).peak,
            "reset_peak_memory_stats": self.reset_peak,
            "memory_stats": lambda device=None: {"num_ooms": self.card(device).ooms, "num_alloc_retries": 0},
            "empty_cache": lambda: None,
            "synchronize": lambda device=None: None,
            "Stream": SimStream,
            "Event": SimEvent,
            "current_stream": lambda device=None: self.current_streams[self.index(device)],
            "stream": stream_ctx,
        }
        previous, _active = _active, self
        try:
            with ExitStack() as stack:
                for name, replacement in methods.items():
                    stack.enter_context(patch.object(torch.cuda, name, replacement))
                yield self
        finally:
            _active = previous
