"""CPU-only CUDA memory accounting, after Fizgig (Apache 2.0).

Only explicit allocate/free calls consume simulated memory; tensors and CUDA streams
are not simulated. Sizes supplied to allocate/free are bytes; card sizes are GiB.
"""
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch

GIB = 2 ** 30


class SimGPU:
    def __init__(self, cards):
        self.cards = [SimpleNamespace(name=name, total_memory=int(gb * GIB), allocated=0, peak=0, ooms=0)
                      for name, gb in cards]
        if not self.cards or any(c.total_memory <= 0 for c in self.cards):
            raise ValueError("at least one positive-size card is required")

    def card(self, device=None):
        if device is None:
            index = 0
        elif isinstance(device, int):
            index = device
        else:
            dev = torch.device(device)
            if dev.type != "cuda":
                raise ValueError("expected a CUDA device")
            index = dev.index if dev.index is not None else 0
        if not 0 <= index < len(self.cards):
            raise ValueError(f"invalid CUDA device {index}")
        return self.cards[index]

    def allocate(self, size, device=None):
        c = self.card(device)
        if size < 0:
            raise ValueError("negative allocation")
        if c.allocated + size > c.total_memory:
            c.ooms += 1
            raise torch.cuda.OutOfMemoryError(f"CUDA out of memory on {device or 'cuda:0'}")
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

    @contextmanager
    def use(self):
        """Patch CUDA queries and no-op cache/synchronization; restore them on exit."""
        methods = {
            "is_available": lambda: True,
            "device_count": lambda: len(self.cards),
            "current_device": lambda: 0,
            "get_device_name": lambda device=None: self.card(device).name,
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
        }
        with ExitStack() as stack:
            for name, replacement in methods.items():
                stack.enter_context(patch.object(torch.cuda, name, replacement))
            yield self
